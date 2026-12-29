"""Offline safety and publication checks for conti-vast."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile
from datetime import datetime, timezone

import cloudpickle

from robots.conti import vast
from robots.conti.runtime import PAIR_FILES


def make_run(root: Path, timestamp="20261228-120000") -> Path:
    run = root / timestamp
    checkpoint = run / "checkpoint"
    checkpoint.mkdir(parents=True)
    xml = b"<mujoco model='fixture'/>{}\n".replace(b"{}", b"")
    (checkpoint / "robot.xml").write_bytes(xml)
    config = {
        "timestamp": timestamp,
        "robot": "conti",
        "algo": "PPO",
        "checkpoint_checksums": True,
        "snapshot_sha256": hashlib.sha256(xml).hexdigest(),
        "source_xml_sha256": hashlib.sha256(b"source xml").hexdigest(),
        "robot_model_path": str(checkpoint / "robot.xml"),
    }
    with (checkpoint / "config.pkl").open("wb") as stream:
        cloudpickle.dump(config, stream)
    (checkpoint / "config.json").write_text(json.dumps(config) + "\n")
    with zipfile.ZipFile(checkpoint / "best_model.zip", "w") as archive:
        archive.writestr("data", "fixture policy archive")
    (checkpoint / "vec_normalize.pkl").write_bytes(b"fixture statistics")
    (checkpoint / "manifest.json").write_text(json.dumps({
        "algorithm": "PPO",
        "snapshot_sha256": config["snapshot_sha256"],
        "source_xml_sha256": config["source_xml_sha256"],
    }) + "\n")
    checksums = {
        name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
        for name in PAIR_FILES
    }
    (checkpoint / "checksums.json").write_text(json.dumps(checksums) + "\n")
    return run


def make_modular_run(root: Path, run_id="20261229-120000-modular-torch") -> Path:
    run = root / run_id
    checkpoint, results, tracking = (run / "checkpoint", run / "results", run / "tracking")
    checkpoint.mkdir(parents=True)
    results.mkdir()
    tracking.mkdir()
    artifacts = {
        "checkpoint/policy.npz": b"policy archive fixture",
        "checkpoint/robot.xml": b"<mujoco model='fixture'/>\n",
        "checkpoint/resolved_config.json": json.dumps({"run_id": run_id}).encode() + b"\n",
        "results/goal_bank.npz": b"goal bank fixture",
        "results/evaluations.npz": b"evaluation fixture",
        "results/replay.npz": b"replay fixture",
        "results/final_eval.json": b"{}\n",
        "tracking/metrics.csv": b"step,reward\n0,0\n",
        "tracking/run.jsonl": b'{"event":"complete"}\n',
    }
    for relative, content in artifacts.items():
        (run / relative).write_bytes(content)
    profile_id = "four_module_glass_trial"
    checkpoint_manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "profile_id": profile_id,
        "files": {
            name.removeprefix("checkpoint/"): hashlib.sha256((run / name).read_bytes()).hexdigest()
            for name in artifacts if name.startswith("checkpoint/")
        },
    }
    (checkpoint / "manifest.json").write_text(json.dumps(checkpoint_manifest) + "\n")
    files = {
        name: hashlib.sha256((run / name).read_bytes()).hexdigest()
        for name in artifacts
    }
    (run / "run_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "run_id": run_id,
        "profile_id": profile_id,
        "files": files,
    }) + "\n")
    return run


def make_running_modular_run(root: Path, run_id="20261229-120000-modular-torch") -> Path:
    run = make_modular_run(root, run_id)
    (run / "results/evaluations.npz").unlink()
    (run / "results/replay.npz").unlink()
    (run / "results/final_eval.json").unlink()
    latest = run / "checkpoint/latest_policy.npz"
    latest.write_bytes((run / "checkpoint/policy.npz").read_bytes())
    checkpoint_manifest = json.loads((run / "checkpoint/manifest.json").read_text())
    checkpoint_manifest["files"]["latest_policy.npz"] = hashlib.sha256(latest.read_bytes()).hexdigest()
    (run / "checkpoint/manifest.json").write_text(json.dumps(checkpoint_manifest) + "\n")
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for relative in ("checkpoint/latest_policy.npz",):
        manifest["files"][relative] = hashlib.sha256((run / relative).read_bytes()).hexdigest()
    for relative in ("results/evaluations.npz", "results/replay.npz", "results/final_eval.json"):
        manifest["files"].pop(relative)
    manifest["complete"] = False
    manifest["state"] = "running"
    manifest_path.write_text(json.dumps(manifest) + "\n")
    return run


def make_reusable_bank(root: Path) -> Path:
    run_id = "20261229-120000-modular-torch"
    run = root / run_id
    checkpoint, results = run / "checkpoint", run / "results"
    checkpoint.mkdir(parents=True)
    results.mkdir()
    xml = b"<mujoco model='fixture'/>\n"
    bank = b"numeric npz fixture"
    (checkpoint / "robot.xml").write_bytes(xml)
    (results / "goal_bank.npz").write_bytes(bank)
    config = {
        "run_id": run_id,
        "profile_id": "four_module_glass_trial",
        "snapshot_xml_sha256": hashlib.sha256(xml).hexdigest(),
        "goal_bank_artifact_sha256": hashlib.sha256(bank).hexdigest(),
        "goal_bank": {"torque_levels_nm": [0.0, 0.0025, 0.005]},
    }
    config_bytes = json.dumps(config).encode() + b"\n"
    (run / "resolved_config.json").write_bytes(config_bytes)
    (checkpoint / "resolved_config.json").write_bytes(config_bytes)
    files = {
        name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
        for name in ("resolved_config.json", "robot.xml")
    }
    (checkpoint / "manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "run_id": run_id,
        "profile_id": config["profile_id"],
        "files": files,
    }) + "\n")
    return results / "goal_bank.npz"


class ContiVastTests(unittest.TestCase):
    def test_local_fetch_publishes_new_rr_compatible_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_run(base / "remote")
            output = base / "logs" / "conti"
            output.mkdir(parents=True)
            old_local = output / "20261227-090000"
            old_local.mkdir()
            (old_local / "keep.txt").write_text("leave intact")

            published = vast.fetch(source_run=source, output_root=output)

            self.assertTrue((published / "checkpoint/best_model.zip").is_file())
            self.assertTrue((published / "transfer.json").is_file())
            self.assertEqual((old_local / "keep.txt").read_text(), "leave intact")
            self.assertEqual(
                vast.validate_checkpoint(
                    published / "checkpoint", expected_timestamp="20261228-120000"
                )["timestamp"],
                "20261228-120000",
            )
            self.assertFalse((published / "tracking").exists())

    def test_incomplete_or_inconsistent_checkpoint_is_never_published(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_run(base / "remote")
            checkpoint = source / "checkpoint"
            (checkpoint / "best_model.zip").write_bytes(b"changed after checksum")
            output = base / "logs" / "conti"

            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                vast.fetch(source_run=source, output_root=output)

            self.assertEqual(list(output.iterdir()), [])

    def test_modular_fetch_publishes_and_verifies_full_run_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_modular_run(base / "remote")
            output = base / "logs" / "conti"

            published = vast.fetch(source_run=source, output_root=output)

            self.assertTrue((published / "checkpoint/policy.npz").is_file())
            self.assertTrue((published / "results/goal_bank.npz").is_file())
            self.assertTrue((published / "results/evaluations.npz").is_file())
            self.assertTrue((published / "results/replay.npz").is_file())
            self.assertTrue((published / "tracking/metrics.csv").is_file())
            self.assertTrue((published / "tracking/run.jsonl").is_file())
            note = json.loads((published / "transfer.json").read_text())
            self.assertFalse(note["checkpoint_only"])
            self.assertEqual(note["verified_files"], 9)
            self.assertEqual(
                vast.validate_modular_run(published, expected_run_id=source.name)["run_id"],
                source.name,
            )

    def test_modular_fetch_publishes_checked_running_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_running_modular_run(base / "remote")
            output = base / "logs/conti"

            published = vast.fetch(source_run=source, output_root=output)

            note = json.loads((published / "transfer.json").read_text())
            self.assertFalse(note["complete"])
            self.assertEqual(note["state"], "running")
            self.assertTrue((published / "checkpoint/latest_policy.npz").is_file())
            self.assertFalse((published / "results/final_eval.json").exists())

    def test_modular_validator_rejects_mismatched_live_state(self):
        with tempfile.TemporaryDirectory() as directory:
            run = make_running_modular_run(Path(directory) / "remote")
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["complete"] = True
            manifest_path.write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError, "complete/state"):
                vast.validate_modular_run(run)

    def test_modular_fetch_rejects_a_changed_goal_bank_before_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_modular_run(base / "remote")
            (source / "results/goal_bank.npz").write_bytes(b"changed after manifest")
            output = base / "logs" / "conti"

            with self.assertRaisesRegex(ValueError, "checksum mismatch: results/goal_bank.npz"):
                vast.fetch(source_run=source, output_root=output)
            self.assertEqual(list(output.iterdir()), [])

    def test_modular_validator_rejects_manifest_paths_outside_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = make_modular_run(Path(directory) / "remote")
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["../escape"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError, "Invalid modular artifact path"):
                vast.validate_modular_run(run)

    def test_in_progress_manifest_blocks_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_run(base / "remote")
            (source / "checkpoint/checksums.json.tmp").write_text("pending")
            with self.assertRaisesRegex(ValueError, "being updated"):
                vast.validate_checkpoint(source / "checkpoint")

    def test_fetch_does_not_deserialize_config_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_run(base / "remote")
            checkpoint = source / "checkpoint"
            (checkpoint / "config.pkl").write_bytes(b"not deserialized by fetch")
            checksums = json.loads((checkpoint / "checksums.json").read_text())
            checksums["config.pkl"] = hashlib.sha256((checkpoint / "config.pkl").read_bytes()).hexdigest()
            (checkpoint / "checksums.json").write_text(json.dumps(checksums) + "\n")

            published = vast.fetch(source_run=source, output_root=base / "logs/conti")

            self.assertTrue((published / "checkpoint/config.pkl").is_file())

    @patch("robots.conti.vast._ssh")
    def test_start_uses_existing_ssh_alias_and_offline_headless_training(self, ssh):
        session = vast.start("vast-profile", "/srv/lama", (), "conti-test")
        self.assertEqual(session, "conti-test")
        remote = ssh.call_args.args[1]
        self.assertIn("tmux new-session -d", remote)
        self.assertIn("remain-on-exit on", remote)
        self.assertIn("WANDB_MODE=offline", remote)
        self.assertIn("MUJOCO_GL=disable", remote)
        self.assertIn("robots.conti.run --arm robots/conti/arm_reference.json --smoke", remote)
        self.assertIn("--workspace robots/conti/workspace_v2.json", remote)

    @patch("robots.conti.vast._ssh")
    def test_start_requires_explicit_online_mode_for_wandb_upload(self, ssh):
        with self.assertRaisesRegex(ValueError, "smoke and pilot modes disable W&B"):
            vast.start("vast-profile", "/srv/lama", (), "conti-test", online=True)
        vast.start("vast-profile", "/srv/lama", ["--skip-test"], "conti-test", online=True)
        self.assertIn("WANDB_MODE=online", ssh.call_args.args[1])

    @patch("robots.conti.vast.subprocess.run")
    def test_rsync_transport_uses_argument_vector_without_shell(self, run):
        run.return_value.returncode = 0
        with tempfile.TemporaryDirectory() as directory:
            vast.RsyncTransport.copy_checkpoint(
                "vast-profile", "/srv/lama/logs/conti/20261228-120000", Path(directory) / "run")
        command = run.call_args.args[0]
        self.assertEqual(command[0], "rsync")
        self.assertIn("--secluded-args", command)
        self.assertIn("--no-links", command)
        self.assertIn("--no-specials", command)
        self.assertIn("--no-devices", command)
        self.assertIn("vast-profile:/srv/lama/logs/conti/20261228-120000/checkpoint/", command)
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_local_transport_refuses_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = make_run(base / "remote")
            (source / "checkpoint/linked").symlink_to(source / "checkpoint/best_model.zip")
            with self.assertRaisesRegex(ValueError, "links and special files"):
                vast.LocalTransport.copy_checkpoint(source, base / "stage")

    @patch("robots.conti.vast.subprocess.run")
    def test_rsync_transport_copies_all_modular_bundle_parts_without_links(self, run):
        run.return_value.returncode = 0
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "stage"
            vast.RsyncTransport.copy_run(
                "vast-profile", "/srv/lama/logs/conti/20261229-120000-modular-torch", destination)
        self.assertEqual(run.call_count, 4)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn("vast-profile:/srv/lama/logs/conti/20261229-120000-modular-torch/checkpoint/", commands[0])
        self.assertIn("vast-profile:/srv/lama/logs/conti/20261229-120000-modular-torch/results/", commands[1])
        self.assertIn("vast-profile:/srv/lama/logs/conti/20261229-120000-modular-torch/tracking/", commands[2])
        self.assertIn("run_manifest.json", commands[3][-2])
        self.assertTrue(all("--no-links" in command and "--no-specials" in command
                            and "--no-devices" in command for command in commands))
        self.assertTrue(all(not call.kwargs.get("shell", False) for call in run.call_args_list))

    @patch("robots.conti.vast._ssh")
    def test_status_returns_dead_pane_exit_and_recent_log(self, ssh):
        ssh.return_value.stdout = "1 0\nSmoke check passed.\n"
        output = vast.status("vast-profile", "conti-test")
        self.assertIn("1 0", output)
        self.assertIn("Smoke check passed", output)
        remote = ssh.call_args.args[1]
        self.assertIn("pane_dead_status", remote)
        self.assertIn("capture-pane", remote)

    @patch("robots.conti.vast._ssh")
    @patch("sys.argv", [
        "conti-vast", "start", "--host", "vast-profile", "--repo", "/srv/lama",
        "--train-args", "--skip-test",
    ])
    def test_cli_passes_train_args_without_opening_a_connection(self, ssh):
        vast.cli()
        self.assertIn("robots.conti.run --skip-test", ssh.call_args.args[1])

    @patch("robots.conti.vast._ssh")
    def test_start_modular_defaults_to_cpu_smoke(self, ssh):
        session = vast.start_modular("vast-profile", "/srv/lama", "conti-cpu-smoke", smoke=True)
        self.assertEqual(session, "conti-cpu-smoke")
        remote = ssh.call_args.args[1]
        self.assertNotIn("torch.cuda.is_available()", remote)
        self.assertIn("tmux new-session -d", remote)
        self.assertIn("robots.conti.modular_train", remote)
        self.assertIn("--device cpu", remote)
        self.assertIn("--smoke", remote)
        self.assertNotIn("--total-timesteps", remote)

    @patch("robots.conti.vast._ssh")
    def test_start_modular_rejects_cuda_until_warp_adapter_is_ready(self, ssh):
        vast.start_modular("vast-profile", "/srv/lama", device="cuda", smoke=True)
        remote = ssh.call_args.args[1]
        self.assertIn("torch.cuda.is_available()", remote)
        self.assertIn("--device cuda --smoke", remote)

    @patch("robots.conti.vast._ssh")
    def test_start_modular_normal_run_uses_requested_device_and_budget(self, ssh):
        vast.start_modular(
            "vast-profile", "/srv/lama", "conti-gpu-run",
            config="robots/conti/custom.json", device="cpu", total_timesteps=12345,
            code_revision="9357F90",
        )
        remote = ssh.call_args.args[1]
        self.assertNotIn("torch.cuda.is_available()", remote)
        self.assertIn("--config robots/conti/custom.json --device cpu", remote)
        self.assertIn("--code-revision 9357f90", remote)
        self.assertIn("--total-timesteps 12345", remote)

    @patch("robots.conti.vast._ssh")
    def test_start_modular_passes_physics_backend_and_device_independently(self, ssh):
        vast.start_modular(
            "vast-profile", "/srv/lama", "conti-mixed-device", device="cpu",
            physics_backend="warp", physics_device="cuda", smoke=True,
        )
        remote = ssh.call_args.args[1]
        self.assertIn("--device cpu --physics-backend warp --physics-device cuda", remote)

    def test_start_modular_rejects_invalid_physics_selection(self):
        with self.assertRaisesRegex(ValueError, "Physics backend"):
            vast.start_modular("vast-profile", "/srv/lama", physics_backend="other")
        with self.assertRaisesRegex(ValueError, "Physics device"):
            vast.start_modular("vast-profile", "/srv/lama", physics_device="cuda:0")

    @patch("robots.conti.vast._ssh")
    @patch("robots.conti.vast.subprocess.run")
    def test_start_modular_cuda_defaults_and_checked_bank_upload(self, run, ssh):
        with tempfile.TemporaryDirectory() as directory:
            bank = make_reusable_bank(Path(directory) / "source")
            bank_info = vast.validate_reusable_bank(bank)
            remote_files = list(bank_info["files"].values())
            ssh.side_effect = [
                subprocess.CompletedProcess([], 0, stdout="", stderr=""),
                subprocess.CompletedProcess([], 0, stdout="".join(
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  file\n"
                    for path in remote_files
                ), stderr=""),
                subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            ]
            run.return_value = subprocess.CompletedProcess([], 0, stdout="", stderr="")

            vast.start_modular("vast-profile", "/srv/lama", device="cuda", reuse_bank=bank,
                               total_timesteps=40_000)

            upload = run.call_args.args[0]
            self.assertIn("rsync", upload[0])
            remote_start = ssh.call_args.args[1]
            self.assertIn("--num-envs 640 --n-steps 25 --batch-size 2000", remote_start)
            self.assertIn("--reuse-bank /srv/lama/logs/conti/.vast-reuse-bank-", remote_start)
            self.assertIn("--total-timesteps 40000", remote_start)

    def test_reusable_bank_validator_rejects_changed_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = make_reusable_bank(Path(directory) / "source")
            bank.write_bytes(b"not the measured bank")
            with self.assertRaisesRegex(ValueError, "goal bank SHA-256"):
                vast.validate_reusable_bank(bank)

    def test_start_modular_rejects_config_escape_and_conflicting_smoke_budget(self):
        with self.assertRaisesRegex(ValueError, "relative path"):
            vast.start_modular("vast-profile", "/srv/lama", config="../outside.json")
        with self.assertRaisesRegex(ValueError, "smoke mode"):
            vast.start_modular("vast-profile", "/srv/lama", smoke=True, total_timesteps=123)
        with self.assertRaisesRegex(ValueError, "commit id"):
            vast.start_modular("vast-profile", "/srv/lama", code_revision="not-a-sha")

    def test_destroy_window_reserves_transfer_and_a_billing_hour(self):
        self.assertEqual(vast.destroy_window_seconds(), 5 * 3600 + 40 * 60)
        with self.assertRaisesRegex(ValueError, "too small"):
            vast.destroy_window_seconds(max_cost=1.0, hourly_cap=0.60, transfer_reserve=1.0)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            vast.destroy_window_seconds(max_cost=5.01)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            vast.destroy_window_seconds(hourly_cap=0.61)

    def test_schedule_destroy_writes_exact_instance_persistent_units(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            unit_dir, cli = base / "units", base / "bin/vastai"
            cli.parent.mkdir()
            cli.write_text("#!/bin/sh\nexit 0\n")
            cli.chmod(0o755)
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                stdout = "active\n" if command[:3] == ["systemctl", "--user", "is-active"] else "yes\n"
                return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

            now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
            result = vast.schedule_destroy(
                "123456", max_cost=2.0, hourly_cap=0.60,
                transfer_reserve=1.0, billing_grace_hours=1.0,
                unit_dir=unit_dir, cli_path=cli, now=now, runner=runner,
            )

            service = unit_dir / "conti-vast-destroy-123456.service"
            timer = unit_dir / "conti-vast-destroy-123456.timer"
            self.assertEqual(result["deadline"], datetime(2026, 12, 29, 12, 40, 0, tzinfo=timezone.utc))
            self.assertIn("destroy instance 123456 --yes", service.read_text())
            self.assertIn("Restart=on-failure", service.read_text())
            self.assertIn("RestartSec=60s", service.read_text())
            self.assertIn("OnCalendar=2026-12-29 12:40:00 UTC", timer.read_text())
            self.assertIn("AccuracySec=1s", timer.read_text())
            self.assertIn("Persistent=true", timer.read_text())
            self.assertEqual(service.stat().st_mode & 0o777, 0o600)
            self.assertEqual(timer.stat().st_mode & 0o777, 0o600)
            self.assertIn(["systemctl", "--user", "enable", "--now", "conti-vast-destroy-123456.timer"], calls)
            self.assertIn(["systemctl", "--user", "is-active", "conti-vast-destroy-123456.timer"], calls)

    def test_schedule_destroy_rejects_non_numeric_id_before_systemd(self):
        with tempfile.TemporaryDirectory() as directory:
            cli = Path(directory) / "vastai"
            cli.write_text("#!/bin/sh\nexit 0\n")
            cli.chmod(0o755)
            runner = Mock()
            with self.assertRaisesRegex(ValueError, "decimal digits"):
                vast.schedule_destroy("123;rm", unit_dir=Path(directory) / "units",
                                      cli_path=cli, runner=runner)
            runner.assert_not_called()

    def test_schedule_destroy_rolls_back_units_if_systemd_enable_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            unit_dir, cli = base / "units", base / "vastai"
            cli.write_text("#!/bin/sh\nexit 0\n")
            cli.chmod(0o755)
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                status = 1 if command[:4] == ["systemctl", "--user", "enable", "--now"] else 0
                return subprocess.CompletedProcess(command, status, stdout="", stderr="failed")

            with self.assertRaisesRegex(RuntimeError, "systemd user command failed"):
                vast.schedule_destroy("777", unit_dir=unit_dir, cli_path=cli,
                                      runner=runner, require_linger=False)
            self.assertFalse((unit_dir / "conti-vast-destroy-777.service").exists())
            self.assertFalse((unit_dir / "conti-vast-destroy-777.timer").exists())
            self.assertIn(["systemctl", "--user", "disable", "--now", "conti-vast-destroy-777.timer"], calls)

    def test_schedule_destroy_refuses_an_inactive_timer(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            unit_dir, cli = base / "units", base / "vastai"
            cli.write_text("#!/bin/sh\nexit 0\n")
            cli.chmod(0o755)

            def runner(command, **kwargs):
                stdout = "inactive\n" if command[:3] == ["systemctl", "--user", "is-active"] else "yes\n"
                return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

            with self.assertRaisesRegex(RuntimeError, "did not enter the active state"):
                vast.schedule_destroy("778", unit_dir=unit_dir, cli_path=cli,
                                      runner=runner, require_linger=False)
            self.assertFalse((unit_dir / "conti-vast-destroy-778.service").exists())
            self.assertFalse((unit_dir / "conti-vast-destroy-778.timer").exists())

    @patch("robots.conti.vast._ssh")
    @patch("sys.argv", [
        "conti-vast", "start-modular", "--host", "vast-profile", "--repo", "/srv/lama",
        "--device", "cpu", "--smoke",
    ])
    def test_cli_exposes_modular_cpu_smoke(self, ssh):
        vast.cli()
        remote = ssh.call_args.args[1]
        self.assertIn("robots.conti.modular_train", remote)
        self.assertIn("--device cpu", remote)
        self.assertIn("--smoke", remote)


if __name__ == "__main__":
    unittest.main()
