"""Static-start diagnostics use only independent torque commands, never the holdout."""

import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from robots.conti.config_baseline import get_config
from robots.conti.env import ResetError, RobotWorldEnv
from robots.conti.test_set import settled_pose


class StaticResetTests(unittest.TestCase):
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
