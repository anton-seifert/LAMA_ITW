"""Small SSH/tmux, checkpoint-return and budget-timer helpers for Conti runs.

No command here creates a cloud instance, installs remote packages, or uploads
the worktree. The remote repository and its virtual environment must already
exist. ``fetch --source`` uses a local copy transport for offline checks.
``arm-destroy`` only schedules deletion of an explicitly supplied instance ID.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import uuid
import zipfile

from robots.conti.runtime import PAIR_FILES
from shared.paths import project_path


_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
_RUN = re.compile(r"[0-9]{8}-[0-9]{6}(?:-[A-Za-z0-9._-]+)?\Z")
_MODULAR_RUN = re.compile(r"[0-9]{8}-[0-9]{6}-modular-torch\Z")
_INSTANCE_ID = re.compile(r"[0-9]{1,20}\Z")
_MAX_RUN_BUDGET_USD = 5.0
_MAX_HOURLY_COST_USD = 0.60
_MIN_TRANSFER_RESERVE_USD = 1.0
_MIN_BILLING_GRACE_HOURS = 1.0
_MODULAR_CUDA_READY = True
_MODULAR_BUNDLE_FILES = (
    "checkpoint/policy.npz",
    "checkpoint/robot.xml",
    "checkpoint/resolved_config.json",
    "results/goal_bank.npz",
    "results/evaluations.npz",
    "results/replay.npz",
    "results/final_eval.json",
    "tracking/metrics.csv",
    "tracking/run.jsonl",
)
_MODULAR_RUNNING_FILES = (
    "checkpoint/latest_policy.npz",
    "checkpoint/robot.xml",
    "checkpoint/resolved_config.json",
    "results/goal_bank.npz",
    "tracking/metrics.csv",
    "tracking/run.jsonl",
)


def _host(value: str) -> str:
    if not _HOST.fullmatch(value):
        raise ValueError("Host must be an SSH config alias; do not include a username or password.")
    return value


def _session(value: str) -> str:
    if not _SESSION.fullmatch(value):
        raise ValueError("Session names may contain letters, numbers, '_' and '-' only.")
    return value


def _remote_path(value: str, *, run_name: bool = False) -> str:
    path = PurePosixPath(value)
    if not path.is_absolute() or any(part in (".", "..") for part in path.parts):
        raise ValueError("Remote paths must be absolute and cannot contain '.' or '..' components.")
    if "\n" in value or "\r" in value or "\0" in value:
        raise ValueError("Remote paths cannot contain control characters.")
    if run_name and not _RUN.fullmatch(path.name):
        raise ValueError("The remote run directory must use a Conti timestamp name.")
    return str(path)


def _ssh(host: str, remote_command: str, *, tty: bool = False, check: bool = True):
    """Use an SSH config alias and existing agent/config credentials only."""
    args = [
        "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-t" if tty else "-T", host, remote_command,
    ]
    result = subprocess.run(args, check=False, text=True, capture_output=not tty)
    if check and result.returncode:
        detail = (result.stderr or "").strip() if not tty else ""
        raise RuntimeError(f"ssh failed with exit status {result.returncode}" + (f": {detail}" if detail else ""))
    return result


def start(host: str, repo: str, train_args=(), session: str | None = None, *, online=False) -> str:
    """Start a headless training command in a detached remote tmux session."""
    host = _host(host)
    repo = _remote_path(repo)
    session = _session(session or (
        "conti-vast-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        + "-" + uuid.uuid4().hex[:6]
    ))
    arguments = list(train_args) or [
        "--arm", "robots/conti/arm_reference.json", "--smoke",
        "--workspace", "robots/conti/workspace_v2.json",
    ]
    if online and any(flag in arguments for flag in ("--smoke", "--pilot")):
        raise ValueError("The Conti smoke and pilot modes disable W&B; remove --online or choose another run mode.")
    if any("\0" in item or "\n" in item or "\r" in item for item in arguments):
        raise ValueError("Training arguments cannot contain control characters.")

    python = str(PurePosixPath(repo) / ".venv/bin/python")
    wandb_mode = "online" if online else "offline"
    training = shlex.join([
        "env", f"WANDB_MODE={wandb_mode}", "MUJOCO_GL=disable", "PYTHONUNBUFFERED=1",
        python, "-m", "robots.conti.run", *arguments,
    ])
    remote = " && ".join((
        f"test -x {shlex.quote(python)}",
        "tmux new-session -d"
        f" -s {shlex.quote(session)}"
        f" -c {shlex.quote(repo)} "
        f"{shlex.quote('tmux set-option -p remain-on-exit on && exec ' + training)}",
    ))
    _ssh(host, remote)
    return session


def start_modular(host: str, repo: str, session: str | None = None, *,
                  config: str = "robots/conti/modular_torch_config.json",
                  device: str = "cpu", total_timesteps: int | None = None,
                  smoke: bool = False, num_envs: int | None = None,
                  n_steps: int | None = None, batch_size: int | None = None,
                  physics_backend: str | None = None,
                  physics_device: str | None = None,
                  reuse_bank: Path | None = None,
                  code_revision: str | None = None) -> str:
    """Start modular PPO with independent policy and physics selections."""
    host = _host(host)
    repo = _remote_path(repo)
    config_path = PurePosixPath(config)
    if (config_path.is_absolute() or not config_path.parts
            or any(part in ("", ".", "..") for part in config_path.parts)
            or "\n" in config or "\r" in config or "\0" in config):
        raise ValueError("Config must be a relative path inside the remote repository.")
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be either 'cpu' or 'cuda'.")
    if physics_backend is not None and physics_backend not in ("auto", "mujoco-cpu", "warp"):
        raise ValueError("Physics backend must be 'auto', 'mujoco-cpu', or 'warp'.")
    if physics_device is not None and physics_device not in ("auto", "cpu", "cuda"):
        raise ValueError("Physics device must be 'auto', 'cpu', or 'cuda'.")
    if code_revision is not None and not re.fullmatch(r"[0-9a-fA-F]{7,64}", code_revision):
        raise ValueError("Code revision must be a 7–64 character hexadecimal commit id.")
    if device == "cuda" and not _MODULAR_CUDA_READY:
        raise ValueError(
            "Modular CUDA training is pending the MuJoCo Warp adapter; use --device cpu for now."
        )
    if smoke and reuse_bank is not None:
        raise ValueError("The modular smoke builds its own reduced bank; omit --reuse-bank.")
    if smoke and total_timesteps is not None:
        raise ValueError("The modular smoke mode uses its own reduced budget; omit --total-timesteps.")
    if total_timesteps is None and not smoke:
        total_timesteps = 10_000_000
    if total_timesteps is not None and (isinstance(total_timesteps, bool)
                                        or not isinstance(total_timesteps, int)
                                        or total_timesteps <= 0):
        raise ValueError("Total timesteps must be a positive integer.")
    overrides = {"num_envs": num_envs, "n_steps": n_steps, "batch_size": batch_size}
    if any(value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0)
           for value in overrides.values()):
        raise ValueError("num_envs, n_steps and batch_size overrides must be positive integers.")
    if device == "cuda" and not smoke:
        num_envs = 640 if num_envs is None else num_envs
        n_steps = 25 if n_steps is None else n_steps
        batch_size = 2000 if batch_size is None else batch_size

    remote_bank = None
    if reuse_bank is not None:
        bank_info = validate_reusable_bank(Path(reuse_bank))
        remote_bank = _upload_reusable_bank(host, repo, bank_info)

    session = _session(session or (
        "conti-modular-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        + "-" + uuid.uuid4().hex[:6]
    ))
    python = str(PurePosixPath(repo) / ".venv/bin/python")
    command = [
        python, "-m", "robots.conti.modular_train",
        "--config", str(config_path), "--device", device,
    ]
    if physics_backend is not None:
        command.extend(("--physics-backend", physics_backend))
    if physics_device is not None:
        command.extend(("--physics-device", physics_device))
    if code_revision is not None:
        command.extend(("--code-revision", code_revision.lower()))
    for option, value in (("--num-envs", num_envs), ("--n-steps", n_steps),
                          ("--batch-size", batch_size)):
        if value is not None:
            command.extend((option, str(value)))
    if remote_bank is not None:
        command.extend(("--reuse-bank", remote_bank))
    if smoke:
        command.append("--smoke")
    else:
        command.extend(("--total-timesteps", str(total_timesteps)))
    training = shlex.join([
        "env", "MUJOCO_GL=disable", "PYTHONUNBUFFERED=1", *command,
    ])
    preflight = [f"test -x {shlex.quote(python)}", "command -v tmux >/dev/null"]
    if remote_bank is not None:
        preflight.append("command -v rsync >/dev/null")
    if device == "cuda" or physics_device == "cuda":
        probe = "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable in this venv'; print(torch.cuda.get_device_name(0))"
        preflight.append(f"{shlex.quote(python)} -c {shlex.quote(probe)}")
    remote = " && ".join((
        *preflight,
        "tmux new-session -d"
        f" -s {shlex.quote(session)}"
        f" -c {shlex.quote(repo)} "
        f"{shlex.quote('tmux set-option -p remain-on-exit on && exec ' + training)}",
    ))
    _ssh(host, remote)
    return session


def destroy_window_seconds(*, max_cost: float = 5.0, hourly_cap: float = 0.60,
                           transfer_reserve: float = 1.0,
                           billing_grace_hours: float = 1.0) -> int:
    """Return a conservative runtime with transfer and one billed hour reserved."""
    values = (max_cost, hourly_cap, transfer_reserve, billing_grace_hours)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("Budget, hourly cap, transfer reserve and billing grace must be finite.")
    if (max_cost <= 0 or max_cost > _MAX_RUN_BUDGET_USD
            or hourly_cap <= 0 or hourly_cap > _MAX_HOURLY_COST_USD
            or transfer_reserve < _MIN_TRANSFER_RESERVE_USD
            or billing_grace_hours < _MIN_BILLING_GRACE_HOURS):
        raise ValueError(
            "Timer limits cannot exceed $5 total or $0.60/hour and must retain "
            "at least $1 for transfer and one billing-hour cushion."
        )
    hours = (max_cost - transfer_reserve) / hourly_cap - billing_grace_hours
    seconds = math.floor(hours * 60) * 60
    if seconds <= 0:
        raise ValueError("Budget is too small for the hourly cap and reserved costs.")
    return seconds


def _vastai_cli(path: str | Path | None = None) -> Path:
    """Find the existing Vast CLI without reading or storing its API key."""
    configured = path or os.environ.get("VASTAI_CLI") or shutil.which("vastai")
    if configured is None:
        configured = Path.home() / ".local/share/codex-tools/vastai-cli/bin/vastai"
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute():
        resolved = shutil.which(str(candidate))
        if resolved is None:
            raise FileNotFoundError("vastai CLI not found; set VASTAI_CLI or install the CLI first.")
        candidate = Path(resolved)
    if (candidate.is_symlink() or not candidate.is_file()
            or not os.access(candidate, os.X_OK)):
        raise FileNotFoundError("vastai CLI must be an executable regular file.")
    if any(char.isspace() for char in str(candidate)):
        raise ValueError("vastai CLI path cannot contain whitespace for the systemd unit.")
    return candidate.resolve()


def _systemd_user(command, *, runner=subprocess.run) -> subprocess.CompletedProcess:
    result = runner(command, check=False, text=True, capture_output=True)
    if result.returncode:
        detail = (result.stderr or "").strip()
        raise RuntimeError(
            f"systemd user command failed with exit status {result.returncode}"
            + (f": {detail}" if detail else "")
        )
    return result


def _require_linger(*, runner=subprocess.run) -> None:
    """Require existing user lingering; never enable or modify it here."""
    user = os.environ.get("USER") or Path.home().name
    result = runner(
        ["loginctl", "show-user", user, "-p", "Linger", "--value"],
        check=False, text=True, capture_output=True,
    )
    if result.returncode or result.stdout.strip().lower() != "yes":
        raise RuntimeError(
            "User systemd lingering must already be enabled for a reboot-persistent timer; "
            "no account setting was changed."
        )


def schedule_destroy(instance_id: str, *, max_cost: float = 5.0,
                     hourly_cap: float = 0.60, transfer_reserve: float = 1.0,
                     billing_grace_hours: float = 1.0,
                     unit_dir: Path | None = None,
                     cli_path: str | Path | None = None,
                     now: datetime | None = None,
                     runner=subprocess.run, require_linger: bool = True) -> dict:
    """Install a persistent one-shot timer to destroy only ``instance_id``."""
    if not isinstance(instance_id, str) or not _INSTANCE_ID.fullmatch(instance_id):
        raise ValueError("Instance ID must contain decimal digits only.")
    seconds = destroy_window_seconds(
        max_cost=max_cost, hourly_cap=hourly_cap,
        transfer_reserve=transfer_reserve,
        billing_grace_hours=billing_grace_hours,
    )
    if require_linger:
        _require_linger(runner=runner)
    cli = _vastai_cli(cli_path)
    if unit_dir is None:
        config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        unit_dir = config_home / "systemd/user"
    unit_dir = Path(unit_dir).expanduser()
    if unit_dir.is_symlink():
        raise ValueError("Systemd unit directory cannot be a symbolic link.")
    unit_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not unit_dir.is_dir():
        raise ValueError("Systemd unit path must be a directory.")
    unit = f"conti-vast-destroy-{instance_id}"
    service_path, timer_path = unit_dir / f"{unit}.service", unit_dir / f"{unit}.timer"
    if service_path.exists() or timer_path.exists():
        raise FileExistsError(f"A destroy timer for instance {instance_id} already exists.")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Timer start time must include a timezone.")
    deadline = (now.astimezone(timezone.utc) + timedelta(seconds=seconds))
    if deadline.microsecond:
        deadline = deadline.replace(microsecond=0) + timedelta(seconds=1)
    service_text = (
        "[Unit]\n"
        f"Description=Destroy Vast.ai instance {instance_id} at the Conti budget deadline\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "Restart=on-failure\n"
        "RestartSec=60s\n"
        f"ExecStart={cli} destroy instance {instance_id} --yes\n"
    )
    timer_text = (
        "[Unit]\n"
        f"Description=Budget deadline for Vast.ai instance {instance_id}\n\n"
        "[Timer]\n"
        f"OnCalendar={deadline.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        "AccuracySec=1s\n"
        "Persistent=true\n"
        f"Unit={unit}.service\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )
    created = []
    try:
        for path, content in ((service_path, service_text), (timer_path, timer_text)):
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
            os.chmod(path, 0o600)
            created.append(path)
        _systemd_user(["systemctl", "--user", "daemon-reload"], runner=runner)
        _systemd_user(
            ["systemctl", "--user", "enable", "--now", f"{unit}.timer"],
            runner=runner,
        )
        active = _systemd_user(
            ["systemctl", "--user", "is-active", f"{unit}.timer"],
            runner=runner,
        )
        if active.stdout.strip() != "active":
            raise RuntimeError("Budget timer did not enter the active state.")
    except Exception:
        runner(
            ["systemctl", "--user", "disable", "--now", f"{unit}.timer"],
            check=False, text=True, capture_output=True,
        )
        for path in created:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        runner(
            ["systemctl", "--user", "daemon-reload"],
            check=False, text=True, capture_output=True,
        )
        raise
    return {
        "instance_id": instance_id,
        "unit": unit,
        "deadline": deadline,
        "runtime_seconds": seconds,
        "max_cost": max_cost,
        "hourly_cap": hourly_cap,
        "transfer_reserve": transfer_reserve,
        "billing_grace_hours": billing_grace_hours,
    }


def status(host: str, session: str) -> str:
    """Return the tmux pane state and recent output for one training session."""
    host, session = _host(host), _session(session)
    target = f"{session}:0.0"
    remote = " && ".join((
        f"tmux has-session -t {shlex.quote(session)}",
        f"tmux display-message -p -t {shlex.quote(target)} '#{{pane_dead}} #{{pane_dead_status}}'",
        f"tmux capture-pane -p -t {shlex.quote(target)} -S -40",
    ))
    result = _ssh(host, remote)
    return result.stdout or ""


def reconnect(host: str, session: str):
    """Attach the current terminal to an existing remote tmux session."""
    host, session = _host(host), _session(session)
    return _ssh(host, f"tmux attach-session -t {shlex.quote(session)}", tty=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_reusable_bank(bank_path: Path) -> dict:
    """Validate the measured bank and its minimal, hash-checked provenance bundle."""
    supplied = Path(bank_path).expanduser()
    absolute = supplied if supplied.is_absolute() else Path.cwd() / supplied
    if any(component.is_symlink() for component in (absolute, *absolute.parents)):
        raise ValueError("Reusable goal bank path cannot traverse symbolic links.")
    try:
        path = supplied.resolve(strict=True)
    except OSError as error:
        raise FileNotFoundError(f"Reusable goal bank does not exist: {supplied}") from error
    if path.name != "goal_bank.npz" or path.parent.name != "results":
        raise ValueError("--reuse-bank expects a run's results/goal_bank.npz path.")
    source_run = path.parent.parent
    if source_run.is_symlink() or path.parent.is_symlink():
        raise ValueError("Reusable bank bundle directories cannot be symbolic links.")
    root_config = source_run / "resolved_config.json"
    checkpoint_dir = source_run / "checkpoint"
    checkpoint_manifest_path = checkpoint_dir / "manifest.json"
    for required in (root_config, checkpoint_manifest_path,
                     checkpoint_dir / "resolved_config.json", checkpoint_dir / "robot.xml", path):
        if required.is_symlink() or not required.is_file() \
                or not stat.S_ISREG(required.lstat().st_mode):
            raise ValueError(f"Reusable bank source artifact is missing or unsafe: {required}.")
    try:
        config_json = json.loads(root_config.read_text(encoding="utf-8"))
        checkpoint_manifest = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
        checkpoint_config = json.loads((checkpoint_dir / "resolved_config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Reusable bank provenance is invalid: {error}") from error
    if not all(isinstance(item, dict) for item in (config_json, checkpoint_manifest, checkpoint_config)):
        raise ValueError("Reusable bank provenance must contain JSON objects.")
    if config_json != checkpoint_config:
        raise ValueError("Root and checkpoint resolved configs disagree.")
    files = checkpoint_manifest.get("files")
    if (not isinstance(files, dict) or checkpoint_manifest.get("run_id") != config_json.get("run_id")
            or checkpoint_manifest.get("profile_id") != config_json.get("profile_id")):
        raise ValueError("Reusable bank checkpoint manifest disagrees with its resolved config.")
    if not {"resolved_config.json", "robot.xml"}.issubset(files):
        raise ValueError("Reusable bank checkpoint manifest must hash resolved_config.json and robot.xml.")
    if _sha256(path) != config_json.get("goal_bank_artifact_sha256"):
        raise ValueError("Reusable goal bank SHA-256 does not match its resolved config.")
    if _sha256(checkpoint_dir / "robot.xml") != config_json.get("snapshot_xml_sha256"):
        raise ValueError("Reusable bank XML checksum does not match its resolved config.")
    transfer_files = {"resolved_config.json": root_config, "results/goal_bank.npz": path,
                      "checkpoint/manifest.json": checkpoint_manifest_path}
    for relative, expected in files.items():
        item = PurePosixPath(relative) if isinstance(relative, str) else PurePosixPath("../invalid")
        if (item.is_absolute() or len(item.parts) != 1 or item.parts[0] in ("", ".", "..")
                or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("Reusable bank checkpoint manifest contains an invalid entry.")
        artifact = checkpoint_dir / item.name
        if artifact.is_symlink() or not artifact.is_file() or not stat.S_ISREG(artifact.lstat().st_mode):
            raise ValueError(f"Reusable bank checkpoint artifact is missing or unsafe: {item.name}.")
        if _sha256(artifact) != expected:
            raise ValueError(f"Reusable bank checkpoint checksum mismatch: {item.name}.")
        transfer_files[f"checkpoint/{item.name}"] = artifact
    fingerprint = hashlib.sha256(
        (_sha256(path) + _sha256(root_config) + _sha256(checkpoint_manifest_path)).encode("ascii")
    ).hexdigest()
    return {"source_run": source_run, "files": transfer_files,
            "bank_sha256": _sha256(path), "fingerprint": fingerprint}


def _upload_reusable_bank(host: str, repo: str, bank_info: dict) -> str:
    """Upload only checked bank provenance files and return their remote bank path."""
    host = _host(host)
    repo = _remote_path(repo)
    cache_name = ".vast-reuse-bank-" + bank_info["fingerprint"][:24]
    remote_root = PurePosixPath(repo) / "logs" / "conti" / cache_name
    with tempfile.TemporaryDirectory(prefix="conti-vast-bank-") as temporary:
        stage = Path(temporary)
        for relative, source in bank_info["files"].items():
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        remote_dirs = (PurePosixPath(repo) / "logs",
                       PurePosixPath(repo) / "logs" / "conti", remote_root)
        checks = [f"test ! -L {shlex.quote(str(directory))}" for directory in remote_dirs]
        checks.append(f"mkdir -p {shlex.quote(str(remote_root))}")
        _ssh(host, " && ".join(checks))
        result = subprocess.run(
            ["rsync", "-rpt", "--secluded-args", "--partial", "--delay-updates",
             "--no-links", "--no-specials", "--no-devices", str(stage) + "/",
             f"{host}:{str(remote_root)}/"],
            check=False, text=True, capture_output=True,
        )
        if result.returncode:
            detail = (result.stderr or "").strip()
            raise RuntimeError(f"Reusable bank rsync failed with exit status {result.returncode}"
                               + (f": {detail}" if detail else ""))
        remote_files = [str(remote_root / relative) for relative in bank_info["files"]]
        checksums = _ssh(host, "sha256sum " + shlex.join(remote_files)).stdout.splitlines()
        actual = [line.split(maxsplit=1)[0] for line in checksums]
        expected = [_sha256(source) for source in bank_info["files"].values()]
        if actual != expected:
            raise RuntimeError("Remote reusable bank provenance hash verification failed.")
    return str(remote_root / "results" / "goal_bank.npz")


def validate_checkpoint(checkpoint: Path, *, expected_timestamp: str | None = None) -> dict:
    """Validate file hashes and public metadata without loading checkpoint pickles."""
    checkpoint = Path(checkpoint)
    required = (*PAIR_FILES, "checksums.json", "config.json", "manifest.json")
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("Checkpoint path must be a regular directory, not a link.")
    missing = [name for name in required if not (checkpoint / name).is_file()]
    if missing:
        raise ValueError("Incomplete checkpoint; missing " + ", ".join(missing))
    if any(not stat.S_ISREG((checkpoint / name).lstat().st_mode) for name in required):
        raise ValueError("Checkpoint files must be regular files; links and special files are refused.")
    if (checkpoint / "checksums.json.tmp").exists():
        raise ValueError("Checkpoint is being updated (checksums.json.tmp exists); retry after it settles.")

    try:
        expected = json.loads((checkpoint / "checksums.json").read_text())
        config_json = json.loads((checkpoint / "config.json").read_text())
        manifest = json.loads((checkpoint / "manifest.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Checkpoint metadata is incomplete or invalid: {error}") from error
    if not all(isinstance(item, dict) for item in (expected, config_json, manifest)):
        raise ValueError("Checkpoint metadata must contain JSON objects.")

    for name in PAIR_FILES:
        recorded = expected.get(name)
        if not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded):
            raise ValueError(f"Missing or invalid SHA-256 entry for {name}.")
        if _sha256(checkpoint / name) != recorded:
            raise ValueError(f"Checkpoint checksum mismatch: {name}.")
    if config_json.get("checkpoint_checksums") is not True:
        raise ValueError("This checkpoint does not declare the current checksum contract.")
    if config_json.get("robot") != "conti":
        raise ValueError("The transferred checkpoint is not a Conti run.")
    if config_json.get("algo") not in ("PPO", "SAC"):
        raise ValueError("Checkpoint config.json has an unsupported algorithm.")
    if not isinstance(config_json.get("timestamp"), str) or not _RUN.fullmatch(config_json["timestamp"]):
        raise ValueError("Checkpoint config.json has an invalid run timestamp.")
    if expected_timestamp is not None and config_json["timestamp"] != expected_timestamp:
        raise ValueError("Source directory and config.json refer to different run timestamps.")
    xml_digest = _sha256(checkpoint / "robot.xml")
    if config_json.get("snapshot_sha256") != xml_digest:
        raise ValueError("config.json does not match the saved XML snapshot.")
    if (manifest.get("algorithm") != config_json.get("algo")
            or manifest.get("snapshot_sha256") != xml_digest
            or manifest.get("source_xml_sha256") != config_json.get("source_xml_sha256")):
        raise ValueError("manifest.json, config.json and the saved XML snapshot disagree.")

    try:
        with zipfile.ZipFile(checkpoint / "best_model.zip") as archive:
            if archive.testzip() is not None:
                raise ValueError("The policy archive is corrupt.")
    except (OSError, zipfile.BadZipFile) as error:
        raise ValueError(f"The policy archive is invalid: {error}") from error

    # config.pkl is deliberately never deserialized in this transfer path.
    return {"timestamp": config_json["timestamp"], "algorithm": config_json["algo"]}


def _regular_run_path(run_path: Path, relative: str) -> Path:
    """Resolve one listed artifact beneath a run, rejecting links and special files."""
    relative_path = PurePosixPath(relative)
    if (relative_path.is_absolute() or not relative_path.parts
            or any(part in ("", ".", "..") for part in relative_path.parts)
            or relative_path.parts[0] not in {"checkpoint", "results", "tracking"}):
        raise ValueError(f"Invalid modular artifact path: {relative}.")
    path = run_path.joinpath(*relative_path.parts)
    current = run_path
    for part in relative_path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Modular bundle transfer refuses symbolic links.")
    if not path.is_file() or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Modular run artifact is missing or not a regular file: {relative}.")
    return path


def validate_modular_run(run_path: Path, *, expected_run_id: str | None = None) -> dict:
    """Validate the complete, non-pickle modular PPO bundle before publishing it."""
    run_path = Path(run_path)
    if run_path.is_symlink() or not run_path.is_dir():
        raise ValueError("Modular run path must be a regular directory, not a link.")
    run_id = expected_run_id or run_path.name
    if not _MODULAR_RUN.fullmatch(run_id):
        raise ValueError("Modular run directory must use a timestamp ending in '-modular-torch'.")

    manifest_path = _regular_run_path(run_path, "checkpoint/manifest.json")
    root_manifest_path = run_path / "run_manifest.json"
    if root_manifest_path.is_symlink() or not root_manifest_path.is_file():
        raise ValueError("Modular run is incomplete; missing regular file run_manifest.json.")
    try:
        checkpoint_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
        config_json = json.loads(
            _regular_run_path(run_path, "checkpoint/resolved_config.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Modular run metadata is incomplete or invalid: {error}") from error
    if not all(isinstance(item, dict) for item in (checkpoint_manifest, manifest, config_json)):
        raise ValueError("Modular run manifests and resolved config must be JSON objects.")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported modular run manifest schema.")
    if manifest.get("run_id") != run_id or config_json.get("run_id") != run_id:
        raise ValueError("Modular run directory, manifest and resolved config disagree on run ID.")
    profile_id = manifest.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("Modular run manifest is missing profile_id.")
    if (checkpoint_manifest.get("profile_id", profile_id) != profile_id
            or checkpoint_manifest.get("run_id", run_id) != run_id):
        raise ValueError("Checkpoint and run manifests disagree on profile_id.")

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("Modular run manifest must contain a files object.")
    complete = manifest.get("complete")
    state = manifest.get("state")
    if complete is None and state is None:
        # Backward compatibility for already completed schema-version-1 runs.
        complete = True
        state = "complete"
    if type(complete) is not bool or state != ("complete" if complete else "running"):
        raise ValueError("Modular run manifest has an invalid complete/state combination.")
    required_files = _MODULAR_BUNDLE_FILES if complete else _MODULAR_RUNNING_FILES
    missing = [name for name in required_files if name not in files]
    if missing:
        kind = "complete" if complete else "running snapshot"
        raise ValueError(f"Modular {kind} manifest is missing checksums for " + ", ".join(missing))
    for relative, expected in files.items():
        if not isinstance(relative, str) or not isinstance(expected, str) \
                or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Modular run manifest contains an invalid relative path or SHA-256.")
        artifact = _regular_run_path(run_path, relative)
        if _sha256(artifact) != expected:
            raise ValueError(f"Modular run checksum mismatch: {relative}.")

    checkpoint_files = checkpoint_manifest.get("files")
    if not isinstance(checkpoint_files, dict):
        raise ValueError("Checkpoint manifest must contain a files object.")
    for relative, expected in checkpoint_files.items():
        item = PurePosixPath(relative) if isinstance(relative, str) else PurePosixPath("../invalid")
        if (item.is_absolute() or len(item.parts) != 1 or item.parts[0] in ("", ".", "..")
                or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("Checkpoint manifest contains an invalid relative path or SHA-256.")
        checkpoint_relative = f"checkpoint/{item.name}"
        artifact = _regular_run_path(run_path, checkpoint_relative)
        if _sha256(artifact) != expected:
            raise ValueError(f"Checkpoint manifest checksum mismatch: {item.name}.")
        if checkpoint_relative in files and files[checkpoint_relative] != expected:
            raise ValueError(f"Run and checkpoint manifests disagree on {item.name}.")
    return {"run_id": run_id, "profile_id": profile_id, "files_verified": len(files),
            "complete": complete, "state": state}


class LocalTransport:
    """Copy a run's checkpoint locally; useful for offline testing without rsync."""

    @staticmethod
    def copy_checkpoint(source_run: Path, destination_run: Path) -> None:
        source = Path(source_run) / "checkpoint"
        if not source.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {source}")
        if source.is_symlink():
            raise ValueError("Checkpoint transfer refuses links and special files.")
        for parent, directories, files in os.walk(source, followlinks=False):
            for name in (*directories, *files):
                path = Path(parent) / name
                mode = path.lstat().st_mode
                if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                    raise ValueError("Checkpoint transfer refuses links and special files.")
        shutil.copytree(source, Path(destination_run) / "checkpoint", symlinks=False)

    @staticmethod
    def copy_run(source_run: Path, destination_run: Path) -> None:
        """Copy the complete modular run after refusing links and special files."""
        source = Path(source_run)
        destination = Path(destination_run)
        if source.is_symlink() or not source.is_dir():
            raise ValueError("Modular run transfer requires a regular source directory.")
        for component in ("checkpoint", "results", "tracking"):
            directory = source / component
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(f"Modular run transfer is missing regular directory {component}.")
            for parent, directories, files in os.walk(directory, followlinks=False):
                for name in (*directories, *files):
                    path = Path(parent) / name
                    mode = path.lstat().st_mode
                    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                        raise ValueError("Modular run transfer refuses links and special files.")
        destination.mkdir(parents=True, exist_ok=True)
        for component in ("checkpoint", "results", "tracking"):
            shutil.copytree(source / component, destination / component, symlinks=False)
        run_manifest = source / "run_manifest.json"
        if run_manifest.is_symlink() or not run_manifest.is_file() \
                or not stat.S_ISREG(run_manifest.lstat().st_mode):
            raise ValueError("Modular run transfer requires a regular run_manifest.json.")
        shutil.copy2(run_manifest, destination / "run_manifest.json")


class RsyncTransport:
    """Copy only the checkpoint directory from an existing remote repository."""

    @staticmethod
    def copy_checkpoint(host: str, remote_run: str, destination_run: Path) -> None:
        host, remote_run = _host(host), _remote_path(remote_run, run_name=True)
        source = f"{host}:{remote_run.rstrip('/')}/checkpoint/"
        checkpoint = Path(destination_run) / "checkpoint"
        checkpoint.mkdir(parents=True, exist_ok=False)
        destination = str(checkpoint) + "/"
        result = subprocess.run(
            ["rsync", "-rpt", "--secluded-args", "--partial", "--delay-updates",
             "--no-links", "--no-specials", "--no-devices", source, destination],
            check=False, text=True, capture_output=True,
        )
        if result.returncode:
            detail = (result.stderr or "").strip()
            raise RuntimeError(f"rsync failed with exit status {result.returncode}" + (f": {detail}" if detail else ""))

    @staticmethod
    def copy_run(host: str, remote_run: str, destination_run: Path) -> None:
        """Copy the full modular run, keeping rsync on regular files/directories."""
        host, remote_run = _host(host), _remote_path(remote_run, run_name=True)
        destination = Path(destination_run)
        destination.mkdir(parents=True, exist_ok=True)
        for component in ("checkpoint", "results", "tracking"):
            target = destination / component
            target.mkdir(parents=True, exist_ok=False)
            source = f"{host}:{remote_run.rstrip('/')}/{component}/"
            result = subprocess.run(
                ["rsync", "-rpt", "--secluded-args", "--partial", "--delay-updates",
                 "--no-links", "--no-specials", "--no-devices", source, str(target) + "/"],
                check=False, text=True, capture_output=True,
            )
            if result.returncode:
                detail = (result.stderr or "").strip()
                raise RuntimeError(
                    f"rsync failed with exit status {result.returncode}"
                    + (f": {detail}" if detail else "")
                )
        source_manifest = f"{host}:{remote_run.rstrip('/')}/run_manifest.json"
        result = subprocess.run(
            ["rsync", "-pt", "--secluded-args", "--partial", "--delay-updates",
             "--no-links", "--no-specials", "--no-devices", source_manifest,
             str(destination / "run_manifest.json")],
            check=False, text=True, capture_output=True,
        )
        if result.returncode:
            detail = (result.stderr or "").strip()
            raise RuntimeError(
                f"rsync failed with exit status {result.returncode}"
                + (f": {detail}" if detail else "")
            )


def fetch(*, source_run: Path | None = None, host: str | None = None,
          remote_run: str | None = None, output_root: Path | None = None,
          transport=None) -> Path:
    """Stage and validate a checkpoint, then publish it under a unique local run name."""
    if source_run is not None:
        if host is not None or remote_run is not None:
            raise ValueError("Use either --source or --host with --remote-run.")
        source_run = Path(source_run).expanduser().resolve()
        run_name = source_run.name
    else:
        if host is None or remote_run is None:
            raise ValueError("Fetch needs --source or both --host and --remote-run.")
        host = _host(host)
        remote_run = _remote_path(remote_run, run_name=True)
        run_name = PurePosixPath(remote_run).name
    if not _RUN.fullmatch(run_name):
        raise ValueError("Source run directory must use a Conti timestamp name.")
    modular = bool(_MODULAR_RUN.fullmatch(run_name))
    if source_run is not None:
        copier = transport or LocalTransport()
        if modular:
            copy = lambda destination: copier.copy_run(source_run, destination)
        else:
            copy = lambda destination: copier.copy_checkpoint(source_run, destination)
    else:
        copier = transport or RsyncTransport()
        if modular:
            copy = lambda destination: copier.copy_run(host, remote_run, destination)
        else:
            copy = lambda destination: copier.copy_checkpoint(host, remote_run, destination)

    root = Path(output_root) if output_root is not None else project_path("logs/conti")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    target = root / f"{run_name}-vast-{stamp}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".conti-vast-stage-", dir=root) as temporary:
        staged = Path(temporary) / run_name
        staged.mkdir()
        copy(staged)
        if modular:
            verified = validate_modular_run(staged, expected_run_id=run_name)
            transfer_note = {
                "source_run": run_name,
                "snapshot_utc": datetime.now(timezone.utc).isoformat(),
                "checkpoint_only": False,
                "complete": verified["complete"],
                "state": verified["state"],
                "bundle_directories": ["checkpoint", "results", "tracking"],
                "verified_files": verified["files_verified"],
                "profile_id": verified["profile_id"],
            }
        else:
            verified = validate_checkpoint(staged / "checkpoint", expected_timestamp=run_name)
            transfer_note = {
                "source_run": run_name,
                "snapshot_utc": datetime.now(timezone.utc).isoformat(),
                "checkpoint_only": True,
                "verified_timestamp": verified["timestamp"],
            }
        (staged / "transfer.json").write_text(json.dumps(transfer_note, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite an existing local run: {target}")
        os.rename(staged, target)
    return target


def cli():
    parser = argparse.ArgumentParser(
        description="Headless Conti tmux control, safe result return and Vast budget timers."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    start_parser = commands.add_parser("start", help="Start remote training in detached tmux (remote repo must be ready).")
    start_parser.add_argument("--host", required=True, help="SSH config alias; credentials stay in SSH config/agent.")
    start_parser.add_argument("--repo", required=True, help="Absolute path to the existing remote worktree.")
    start_parser.add_argument("--session", help="Optional tmux session name.")
    start_parser.add_argument("--online", action="store_true",
                              help="Allow W&B online upload. Default is local offline logging.")
    start_parser.add_argument("--train-args", nargs=argparse.REMAINDER,
                              help="Arguments for robots.conti.run after --train-args; defaults to arm_reference/workspace_v2 smoke.")

    modular_parser = commands.add_parser(
        "start-modular", help="Start modular PyTorch PPO on an existing CUDA/CPU SSH host."
    )
    modular_parser.add_argument("--host", required=True, help="SSH config alias; credentials stay in SSH config/agent.")
    modular_parser.add_argument("--repo", required=True, help="Absolute path to the existing remote worktree.")
    modular_parser.add_argument("--session", help="Optional tmux session name.")
    modular_parser.add_argument("--config", default="robots/conti/modular_torch_config.json",
                                help="Config path relative to the remote repo.")
    modular_parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu",
                                help="Torch policy/optimizer device (default cpu).")
    modular_parser.add_argument("--physics-backend", choices=("auto", "mujoco-cpu", "warp"),
                                help="Physics backend, selected independently from --device.")
    modular_parser.add_argument("--physics-device", choices=("auto", "cpu", "cuda"),
                                help="Physics device, selected independently from --device.")
    modular_parser.add_argument("--total-timesteps", type=int,
                                help="Training budget; defaults to 10,000,000 outside --smoke.")
    modular_parser.add_argument("--num-envs", type=int,
                                help="Override vector world count (CUDA defaults to 640).")
    modular_parser.add_argument("--n-steps", type=int,
                                help="Override PPO steps per world per rollout (CUDA defaults to 25).")
    modular_parser.add_argument("--batch-size", type=int,
                                help="Override PPO minibatch size (CUDA defaults to 2000).")
    modular_parser.add_argument("--reuse-bank", type=Path,
                                help="Upload a checked local measured goal-bank bundle; skips remote bank scan.")
    modular_parser.add_argument("--code-revision",
                                help="Commit id to record for a source bundle without remote .git metadata.")
    modular_parser.add_argument("--smoke", action="store_true",
                                help="Run the short pipeline check; this is not a quality evaluation.")

    for name in ("status", "reconnect"):
        sub = commands.add_parser(name, help=f"{name.capitalize()} an existing remote tmux session.")
        sub.add_argument("--host", required=True, help="SSH config alias.")
        sub.add_argument("--session", required=True)

    fetch_parser = commands.add_parser("fetch", help="Verify and publish a completed run or safe live snapshot.")
    fetch_source = fetch_parser.add_mutually_exclusive_group(required=True)
    fetch_source.add_argument("--source", type=Path, help="Local Conti run directory for offline transfer checks.")
    fetch_source.add_argument("--host", help="SSH config alias for rsync.")
    fetch_parser.add_argument("--remote-run", help="Absolute remote run directory; required with --host.")
    fetch_parser.add_argument("--output-root", type=Path, help="Local destination root (default logs/conti).")

    destroy_parser = commands.add_parser(
        "arm-destroy", help="Schedule a persistent destroy timer for one exact Vast instance ID."
    )
    destroy_parser.add_argument("--instance-id", required=True, help="Numeric ID returned for the rented instance.")
    destroy_parser.add_argument("--max-cost", type=float, default=5.0,
                                help="Hard run budget in USD (default 5.00).")
    destroy_parser.add_argument("--hourly-cap", type=float, default=0.60,
                                help="Maximum all-in price per hour, including disk (default 0.60).")
    destroy_parser.add_argument("--transfer-reserve", type=float, default=1.0,
                                help="Dollars reserved for data transfer (default 1.00).")
    destroy_parser.add_argument("--billing-grace-hours", type=float, default=1.0,
                                help="One-hour billing/teardown cushion (default 1.00).")

    args = parser.parse_args()
    try:
        if args.command == "start":
            train_args = args.train_args or []
            if train_args and train_args[0] == "--":
                train_args = train_args[1:]
            session = start(args.host, args.repo, train_args, args.session, online=args.online)
            print(f"Started tmux session {session} on {args.host}.")
        elif args.command == "start-modular":
            session = start_modular(
                args.host, args.repo, args.session,
                config=args.config, device=args.device,
                total_timesteps=args.total_timesteps, smoke=args.smoke,
                num_envs=args.num_envs, n_steps=args.n_steps,
                batch_size=args.batch_size, reuse_bank=args.reuse_bank,
                physics_backend=args.physics_backend, physics_device=args.physics_device,
                code_revision=args.code_revision,
            )
            print(f"Started modular PPO tmux session {session} on {args.host}.")
        elif args.command == "status":
            print(status(args.host, args.session), end="")
        elif args.command == "reconnect":
            reconnect(args.host, args.session)
        elif args.command == "arm-destroy":
            timer = schedule_destroy(
                args.instance_id, max_cost=args.max_cost, hourly_cap=args.hourly_cap,
                transfer_reserve=args.transfer_reserve,
                billing_grace_hours=args.billing_grace_hours,
            )
            print(
                f"Scheduled destroy for Vast instance {timer['instance_id']} at "
                f"{timer['deadline'].isoformat()} (budget ${timer['max_cost']:.2f}, "
                f"${timer['hourly_cap']:.2f}/h cap, ${timer['transfer_reserve']:.2f} transfer reserve)."
            )
        else:
            if args.host and not args.remote_run:
                parser.error("--remote-run is required with --host.")
            if args.remote_run and not args.host:
                parser.error("--remote-run requires --host.")
            target = fetch(source_run=args.source, host=args.host, remote_run=args.remote_run,
                           output_root=args.output_root)
            print(f"Published verified checkpoint snapshot: {target}")
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    cli()
