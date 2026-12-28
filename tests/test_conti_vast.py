"""Offline safety and publication checks for conti-vast."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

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


if __name__ == "__main__":
    unittest.main()
