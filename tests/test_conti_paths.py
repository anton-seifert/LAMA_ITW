"""Exercise run layout and legacy lookup without loading policies or starting training."""

from contextlib import chdir
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from shared.models import model_paths, output_path, result_directory


class ContiPathTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        project = patch("shared.paths.PROJECT_ROOT", self.root)
        project.start()
        self.addCleanup(project.stop)
        self.config = {"robot": "conti", "algo": "PPO", "timestamp": "run"}

    def test_run_layout_is_independent_of_cwd_and_algorithm(self):
        run = self.root / "logs/conti/run"
        with TemporaryDirectory() as cwd, chdir(cwd):
            for category, relative in {
                "models": "checkpoint",
                "evaluations": "results",
                "tensorboard": "tracking/tensorboard",
                "wandb": "tracking/wandb",
                "validation": "tracking/validation",
                "monitor_logs": "tracking/monitor_logs",
            }.items():
                with self.subTest(category=category):
                    self.assertEqual(output_path(self.config, category), run / relative)
            for algo in ("PPO", "SAC"):
                self.assertEqual(model_paths(dict(self.config, algo=algo)), (
                    run / "checkpoint/best_model.zip", run / "checkpoint/vec_normalize.pkl"
                ))
        self.assertFalse(run.exists())

    def test_explicit_timestamp_checks_legacy_paths_without_changing_training(self):
        custom = self.root / "custom"
        config = dict(self.config, output_root=custom)
        old = self.root / "robots/conti/models/PPO/run/best_model.zip"
        old.parent.mkdir(parents=True)
        old.touch()
        self.assertEqual(model_paths(config, timestamp="run")[0], old)
        other = custom / "models/PPO/run/best_model.zip"
        other.parent.mkdir(parents=True)
        other.touch()
        self.assertEqual(model_paths(config, timestamp="run")[0], other)
        new = custom / "run/checkpoint/best_model.zip"
        self.assertEqual(model_paths(config)[0], new)
        new.parent.mkdir(parents=True)
        # A partial new checkpoint must surface the missing file, not replay an old policy.
        self.assertEqual(model_paths(config, timestamp="run")[0], new)
        new.touch()
        self.assertEqual(model_paths(config, timestamp="run")[0], new)

    def test_explicit_model_wins_and_keeps_adjacent_stats(self):
        for path in (Path("archive/custom.zip"), self.root / "outside/custom.zip"):
            expected = self.root / path
            self.assertEqual(model_paths(self.config, "other", path),
                             (expected, expected.with_name("vec_normalize.pkl")))

    def test_result_directories_are_unique_and_follow_the_checkpoint(self):
        model = self.root / "copied/run/checkpoint/best_model.zip"
        model.parent.mkdir(parents=True)
        model.touch()
        with patch("shared.models.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 24, 19, 52, tzinfo=timezone.utc)
            first = result_directory(model, "test")
            second = result_directory(model, "test")
            replay = result_directory(model, "replay")
            clock.now.assert_called_with(timezone.utc)
        self.assertNotEqual(first, second)
        for folder, kind in ((first, "test"), (second, "test"), (replay, "replay")):
            self.assertTrue(folder.is_dir())
            self.assertEqual(folder.parent, self.root / "copied/run/results")
            self.assertTrue(folder.name.startswith(f"{kind}-20261224-195200-"))
        self.assertEqual(list(model.parent.iterdir()), [model])

    def test_archive_reports_are_separate(self):
        legacy = self.root / "archive/models/SAC/previous/best_model.zip"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"untouched")
        report = result_directory(legacy, "test")
        self.assertEqual(report.parent, self.root / "logs/conti/previous/results")
        self.assertEqual(list(legacy.parent.iterdir()), [legacy])
        self.assertEqual(legacy.read_bytes(), b"untouched")

    def test_reject_invalid_run_and_report_names(self):
        for timestamp in ("", ".", "..", "../elsewhere", "/tmp/run"):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                model_paths(self.config, timestamp)
        with self.assertRaises(ValueError):
            result_directory("model.zip", "../elsewhere")

    def test_rigid_arm_paths_are_unchanged(self):
        for robot in ("dof2", "dof3"):
            config = dict(self.config, robot=robot)
            expected = self.root / "models/PPO_training/best_models/best_model_run/best_model.zip"
            self.assertEqual(model_paths(config)[0], expected)
            config["output_root"] = "custom"
            self.assertEqual(model_paths(config)[0], self.root / "custom/models/PPO/run/best_model.zip")
            self.assertEqual(output_path(config, "videos", "other"), self.root / "custom/videos/PPO/other")


if __name__ == "__main__":
    unittest.main()
