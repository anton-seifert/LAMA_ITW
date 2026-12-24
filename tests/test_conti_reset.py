"""Static-start diagnostics use only independent torque commands, never the holdout."""

import csv
import io
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from robots.conti.config_baseline import get_config
from robots.conti.check_starts import check, probes
from robots.conti.env import ResetError, RobotWorldEnv
from robots.conti.test_set import settled_pose


class StaticResetTests(unittest.TestCase):
    def test_static_check_distinguishes_drift_and_reference_error(self):
        case = {"case_id": 17, "seed": 3, "start_torque": [0] * 4, "target_generation_torque": [0] * 4,
                "target_pos": [0, 0, 0.4]}
        stream = io.StringIO()
        with RobotWorldEnv(get_config()) as env:
            self.assertEqual(check(env, {"cases": [case]}, stream), 1)
        start, target = csv.DictReader(io.StringIO(stream.getvalue()))
        self.assertEqual((start["case"], start["status"]), ("17_start", "ok"))
        self.assertEqual(target["case"], "17_target")
        self.assertIn("reference mismatch", target["status"])
        self.assertLess(float(target["drift_mm"]), 1.0)
        self.assertGreater(float(target["reference_error_mm"]), 100)

    def test_static_check_preserves_failed_resets_and_skips_negative_goal(self):
        cases = [{"case_id": 20, "seed": 42, "start_torque": [.04, 0, 0, 0],
                  "target_generation_torque": None}]
        stream = io.StringIO()
        with RobotWorldEnv(dict(get_config(), settling_timeout_s=0.11)) as env:
            self.assertEqual(check(env, {"cases": cases}, stream), 1)
        row, = csv.DictReader(io.StringIO(stream.getvalue()))
        self.assertEqual(row["case"], "20_start")
        self.assertIn("timeout", row["status"])
        self.assertEqual(row["drift_mm"], "")
        self.assertEqual(len(list(probes())), 9)

    def test_idle_pose_can_settle_when_timeout_equals_window(self):
        env = RobotWorldEnv(dict(get_config(), settling_timeout_s=0.1, settling_window_s=0.1))
        self.addCleanup(env.close)
        _, info = env.reset(options={"start_torque": [0] * 4, "target_pos": [0, 0, .6]})
        self.assertAlmostEqual(info["settling_time_s"], 0.1)

    def test_constant_load_stays_within_one_mm(self):
        for xml in ("continuums_robot.xml", "continuums_robot_spring.xml"):
            env = RobotWorldEnv(dict(get_config(), robot_model_path="assets/" + xml))
            self.addCleanup(env.close)
            for torque in ([0] * 4, [0.02, 0.06, 0.01, 0.04], [0.075, 0, 0, 0]):
                with self.subTest(xml=xml, torque=torque):
                    xyz = settled_pose(env, torque, 303)
                    self.assertTrue(np.isfinite(xyz).all())
                    self.assertGreaterEqual(env.info["settling_time_s"], env.settle_window)
                    self.assertEqual(env.info["reset_attempts"], 1)
                    self.assertEqual(env.steps_passed, 0)
                    np.testing.assert_array_equal(env.data.ctrl, torque)
                    self.assertTrue(np.all(np.abs(env.info["start_vel"]) < env.velocity_limits))

    def test_timeout_does_not_replace_a_fixed_case(self):
        config = dict(get_config(), settling_timeout_s=0.11, reset_attempts=2)
        env = RobotWorldEnv(config)
        self.addCleanup(env.close)
        case = {"start_torque": [0.075, 0, 0, 0], "target_pos": [0, 0, 0.5]}
        with self.assertRaisesRegex(ResetError, "1 attempt.*timeout"):
            env.reset(seed=12, options=case)
        np.testing.assert_array_equal(env.data.ctrl, case["start_torque"])
        with self.assertRaisesRegex(ResetError, "2 attempt"):
            env.reset(seed=123)

    def test_single_velocity_spike_restarts_the_window(self):
        env = RobotWorldEnv(get_config())
        self.addCleanup(env.close)
        real_velocity = mujoco.mj_objectVelocity
        def spike(model, data, kind, site, out, local):
            real_velocity(model, data, kind, site, out, local)
            if np.isclose(data.time, 0.06):
                out[3] = 2 * env.tcp_limit
        with patch.object(mujoco, "mj_objectVelocity", side_effect=spike):
            _, info = env.reset(options={"start_torque": [0] * 4, "target_pos": [0, 0, 0.5]})
        self.assertGreater(info["settling_time_s"], 0.16)

    def test_invalid_thresholds(self):
        for key, value in (("settling_timeout_s", .01), ("settling_window_s", 0),
                           ("settling_tcp_m_s", float("nan")), ("reset_attempts", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                RobotWorldEnv({**get_config(), key: value})
