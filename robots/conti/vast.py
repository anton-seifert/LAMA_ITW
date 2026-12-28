"""Small SSH/tmux and checkpoint-return helper for headless Conti runs.

No command here creates a cloud instance, installs remote packages, or uploads
the worktree. The remote repository and its virtual environment must already
exist. ``fetch --source`` uses a local copy transport for offline checks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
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


def fetch(*, source_run: Path | None = None, host: str | None = None,
          remote_run: str | None = None, output_root: Path | None = None,
          transport=None) -> Path:
    """Stage and validate a checkpoint, then publish it under a unique local run name."""
    if source_run is not None:
        if host is not None or remote_run is not None:
            raise ValueError("Use either --source or --host with --remote-run.")
        source_run = Path(source_run).expanduser().resolve()
        run_name = source_run.name
        copier = transport or LocalTransport()
        copy = lambda destination: copier.copy_checkpoint(source_run, destination)
    else:
        if host is None or remote_run is None:
            raise ValueError("Fetch needs --source or both --host and --remote-run.")
        host = _host(host)
        remote_run = _remote_path(remote_run, run_name=True)
        run_name = PurePosixPath(remote_run).name
        copier = transport or RsyncTransport()
        copy = lambda destination: copier.copy_checkpoint(host, remote_run, destination)
    if not _RUN.fullmatch(run_name):
        raise ValueError("Source run directory must use a Conti timestamp name.")

    root = Path(output_root) if output_root is not None else project_path("logs/conti")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    target = root / f"{run_name}-vast-{stamp}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".conti-vast-stage-", dir=root) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        copy(staged)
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
    parser = argparse.ArgumentParser(description="Headless Conti tmux control and safe checkpoint return.")
    commands = parser.add_subparsers(dest="command", required=True)

    start_parser = commands.add_parser("start", help="Start remote training in detached tmux (remote repo must be ready).")
    start_parser.add_argument("--host", required=True, help="SSH config alias; credentials stay in SSH config/agent.")
    start_parser.add_argument("--repo", required=True, help="Absolute path to the existing remote worktree.")
    start_parser.add_argument("--session", help="Optional tmux session name.")
    start_parser.add_argument("--online", action="store_true",
                              help="Allow W&B online upload. Default is local offline logging.")
    start_parser.add_argument("--train-args", nargs=argparse.REMAINDER,
                              help="Arguments for robots.conti.run after --train-args; defaults to arm_reference/workspace_v2 smoke.")

    for name in ("status", "reconnect"):
        sub = commands.add_parser(name, help=f"{name.capitalize()} an existing remote tmux session.")
        sub.add_argument("--host", required=True, help="SSH config alias.")
        sub.add_argument("--session", required=True)

    fetch_parser = commands.add_parser("fetch", help="Verify and publish a new local checkpoint snapshot.")
    fetch_source = fetch_parser.add_mutually_exclusive_group(required=True)
    fetch_source.add_argument("--source", type=Path, help="Local Conti run directory for offline transfer checks.")
    fetch_source.add_argument("--host", help="SSH config alias for rsync.")
    fetch_parser.add_argument("--remote-run", help="Absolute remote run directory; required with --host.")
    fetch_parser.add_argument("--output-root", type=Path, help="Local destination root (default logs/conti).")

    args = parser.parse_args()
    try:
        if args.command == "start":
            train_args = args.train_args or []
            if train_args and train_args[0] == "--":
                train_args = train_args[1:]
            session = start(args.host, args.repo, train_args, args.session, online=args.online)
            print(f"Started tmux session {session} on {args.host}.")
        elif args.command == "status":
            print(status(args.host, args.session), end="")
        elif args.command == "reconnect":
            reconnect(args.host, args.session)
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
