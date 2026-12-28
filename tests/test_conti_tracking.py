"""Verify robot snapshots and W&B calls without using a W&B account or training."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from robots.conti.tracking import ValidationCallback, log_test_summary, publish_robot
from shared.paths import project_path


class RobotArtifactTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = Path(directory.name)
        self.xml = self.checkpoint / "robot.xml"
        self.xml.write_bytes(project_path("assets/continuums_robot.xml").read_bytes())
        self.config = {"max_motor_torque_nm": 4.6, "max_control_torque_nm": 0.1, "pulley_radius_m": 0.01}
        (self.checkpoint / "config.json").write_text(json.dumps(self.config))
        (self.checkpoint / "manifest.json").write_text("{}")
        artifact = patch("robots.conti.tracking.wandb.Artifact")
        self.artifact = artifact.start()
        self.addCleanup(artifact.stop)

    def test_disabled_still_saves_compiled_masses_and_joint_stiffness(self):
        publish_robot(None, self.checkpoint, self.config)
        params = json.loads((self.checkpoint / "parameters.json").read_text())
        self.assertEqual(params["xml_sha256"], hashlib.sha256(self.xml.read_bytes()).hexdigest())
        self.assertEqual(len(params["segments"]["masses_kg"]), 6)
        self.assertAlmostEqual(sum(params["segments"]["masses_kg"]), 0.22619467)
        self.assertEqual(params["segments"]["bending_stiffness_nm_per_rad"], [2] * 6)
        self.assertEqual(params["segments"]["axial_stiffness_n_per_m"], [])
        self.assertEqual(params["transmission"], self.config)
        self.assertIn("XML", params["calibration"])
        self.artifact.assert_not_called()

    def test_online_saves_original_segments_and_effective_transmission(self):
        self.xml.write_bytes(project_path("assets/continuum_parametric.xml").read_bytes())
        run = Mock(offline=False, disabled=False, config={})
        logged = run.log_artifact.return_value
        logged.version = "v8"
        publish_robot(run, self.checkpoint, self.config)
        params = json.loads((self.checkpoint / "parameters.json").read_text())
        self.assertEqual(params["segments"]["masses_kg"], [0.028] * 5)
        self.assertEqual(params["segments"]["axial_stiffness_n_per_m"], [490.5] * 5)
        self.assertEqual(params["transmission"], self.config)
        self.assertIn("provisional", params["calibration"].lower())
        self.assertEqual(run.config["robot_masses_kg"], [0.028] * 5)
        self.assertEqual(run.config["robot_artifact_version"], "v8")
        self.assertEqual(run.config["robot_bending_stiffness_nm_per_rad"],
                         params["segments"]["bending_stiffness_nm_per_rad"])
        self.assertEqual(self.artifact.call_args.kwargs["type"], "robot")
        files = self.artifact.return_value.add_file.call_args_list
        self.assertEqual({entry.kwargs["name"] for entry in files},
                         {"robot.xml", "config.json", "manifest.json", "parameters.json"})
        for entry in files:
            self.assertTrue(Path(entry.args[0]).is_file())
        run.log_artifact.assert_called_once_with(self.artifact.return_value)
        logged.wait.assert_called_once_with()

    def test_offline_stages_spring_model_without_waiting(self):
        self.xml.write_bytes(project_path("assets/continuums_robot_spring.xml").read_bytes())
        run = Mock(offline=True, disabled=False, config={})
        publish_robot(run, self.checkpoint, self.config)
        run.log_artifact.assert_called_once()
        run.log_artifact.return_value.wait.assert_not_called()
        self.assertNotIn("robot_artifact_version", run.config)
        self.assertEqual(run.config["robot_axial_stiffness_n_per_m"], [500] * 6)
        self.assertTrue((self.checkpoint / "parameters.json").exists())

    def test_upload_error_propagates_with_local_copy(self):
        run = Mock(offline=False, disabled=False)
        run.log_artifact.return_value.wait.side_effect = RuntimeError("upload failed")
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            publish_robot(run, self.checkpoint, self.config)
        self.assertTrue((self.checkpoint / "parameters.json").exists())


class MetricTests(unittest.TestCase):
    def test_partial_reports_cannot_overwrite_the_benchmark(self):
        run = Mock(disabled=False, summary={})
        summary = {"cases": 500, "successes": 400, "success_rate": 0.8, "reset_failures": 3,
                   "suite_version": 2, "suite_sha256": "abc", "benchmark_complete": True,
                   "sampling_groups": {"training_geometry": {"cases": 130, "success_rate": 0.9}}}
        log_test_summary(run, summary)
        log_test_summary(run, dict(summary, cases=1, successes=0, success_rate=0, benchmark_complete=False))
        self.assertEqual(run.summary["test/success_rate"], 0.8)
        self.assertEqual(run.summary["test/cases"], 500)
        self.assertEqual(run.summary["test/reset_failures"], 3)
        self.assertEqual(run.summary["test/suite_version"], 2)
        self.assertEqual(run.summary["test/training_geometry/success_rate"], 0.9)
        self.assertEqual(run.summary["partial_test/cases"], 1)
        self.assertEqual(run.summary["partial_test/success_rate"], 0)
        log_test_summary(None, summary)

    def test_validation_counts_episodes_once_across_workers(self):
        env = Mock(spec=VecEnv, num_envs=2)
        env.env_is_wrapped.return_value = [False, False]
        # Five episodes split as two on worker 0 and three on worker 1.
        env.step.return_value = (None, np.zeros(2), [True, True],
                                 [{"is_success": True}, {"is_success": False}])
        model = Mock()
        model.get_env.return_value = env
        model.get_vec_normalize_env.return_value = None
        model.predict.return_value = (None, None)
        run = Mock(disabled=False)
        refresh = self.enterContext(patch("robots.conti.tracking.write_tables"))
        callback = ValidationCallback(env, run=run, eval_freq=2, n_eval_episodes=5, warn=False,
                                      verbose=0, fixed_seed=1111, monitor_run=Path("demo"))
        callback.init_callback(model)
        for model.num_timesteps in (8, 16, 24, 32):
            self.assertTrue(callback.on_step())
            self.assertEqual(refresh.call_count, model.num_timesteps // 16)
        refresh.side_effect = ValueError("Incomplete row")
        with self.assertWarnsRegex(UserWarning, "Incomplete row"):
            callback.on_training_end()
        self.assertEqual(refresh.call_args_list, [call(Path("demo"))] * 3)
        self.assertEqual(run.log.call_args_list, [
            call({"validation/success_rate": 0.4, "validation/transitions": 16}),
            call({"validation/success_rate": 0.4, "validation/transitions": 32}),
        ])
        self.assertEqual(env.step.call_count, 6)
        self.assertEqual(env.seed.call_args_list, [call(1111), call(1111)])
        env.step.return_value = (None, np.zeros(2), [True, True], [{}, {"is_success": True}])
        callback.on_step()
        with self.assertRaisesRegex(RuntimeError, "Expected 5 validation is_success flags"):
            callback.on_step()
        self.assertEqual(run.log.call_count, 2)


if __name__ == "__main__":
    unittest.main()
