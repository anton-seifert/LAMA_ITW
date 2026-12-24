"""Kinematic tests for the module-level soft limit, without policy rollouts."""

import unittest

import mujoco
import numpy as np

from robots.conti.bending import ModuleBending
from shared.paths import PROJECT_ROOT


def load_robot(filename):
    model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets" / filename))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class ModuleBendingTests(unittest.TestCase):
    def test_straight_and_pure_twist(self):
        for asset in ("continuums_robot.xml", "continuums_robot_spring.xml"):
            with self.subTest(asset=asset):
                model, data = load_robot(asset)
                measure = ModuleBending(model, 45, 2).measure
                angles, reward = measure(data)
                np.testing.assert_array_equal(angles, np.zeros(6))
                self.assertEqual(reward, 0)
                data.joint("joint1").qpos[:] = [np.cos(0.3), 0, 0, np.sin(0.3)]
                mujoco.mj_forward(model, data)
                angles, reward = measure(data)
                np.testing.assert_array_equal(angles, np.zeros(6))
                self.assertEqual(reward, 0)
                data.joint("joint2").qpos[:] = [np.cos(0.5), 0, np.sin(0.5), 0]
                mujoco.mj_forward(model, data)
                angles, reward = measure(data)
                np.testing.assert_allclose(angles, [0, np.rad2deg(1), 0, 0, 0, 0], atol=1e-10)
                self.assertAlmostEqual(reward, -2 * (1 - np.pi / 4) ** 2)

    def test_opposing_modules_and_squared_excess(self):
        model, data = load_robot("continuum_parametric.xml")
        measure = ModuleBending(model, 45, 3).measure
        for left, right in ((30, -30), (30, 30), (45, -45), (50, -30), (50, -50)):
            with self.subTest(left=left, right=right):
                # Set coordinates for a kinematic measurement, without solving stops.
                for segment, angle in enumerate((left, right), 1):
                    for elem in range(1, 6):
                        data.joint(f"seg{segment}_elem{elem}_bend_y").qpos[0] = np.deg2rad(angle / 5)
                mujoco.mj_forward(model, data)
                angles, reward = measure(data)
                np.testing.assert_allclose(angles, [left, abs(right), 0, 0, 0], atol=1e-10)
                count = int(left == 50) + int(right == -50)
                self.assertAlmostEqual(reward, -3 * count * np.deg2rad(5) ** 2)

    def test_spatial_angle_uses_local_axes(self):
        model, data = load_robot("continuum_parametric.xml")
        data.joint("seg1_elem1_bend_y").qpos[0] = np.deg2rad(15)
        data.joint("seg2_elem1_bend_x").qpos[0] = np.deg2rad(30)
        data.joint("seg2_elem1_bend_y").qpos[0] = np.deg2rad(40)
        mujoco.mj_forward(model, data)
        angles, reward = ModuleBending(model, 40, 2).measure(data)
        angle = np.arccos(np.cos(np.deg2rad(30)) * np.cos(np.deg2rad(40)))
        np.testing.assert_allclose(angles, [15, np.rad2deg(angle), 0, 0, 0], atol=1e-10)
        self.assertAlmostEqual(reward, -2 * (angle - np.deg2rad(40)) ** 2)

    def test_missing_frames_and_disabled_reward(self):
        model = mujoco.MjModel.from_xml_string("<mujoco/>")
        angles, reward = ModuleBending(model, 45, 0).measure(mujoco.MjData(model))
        self.assertEqual(angles.shape, (0,))
        self.assertEqual(reward, 0)
        with self.assertRaisesRegex(ValueError, "requires boundary"):
            ModuleBending(model, 45, 1)
        incomplete = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><site name="boundary_0_center"/>'
            '<site name="boundary_2_center"/></worldbody></mujoco>'
        )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            ModuleBending(incomplete, 45, 1)
        self.assertEqual(ModuleBending(incomplete, 45, 0).measure(mujoco.MjData(incomplete))[0].size, 0)

    def test_environment_records_one_penalty_per_step(self):
        from robots.conti.config_baseline import get_config
        from robots.conti.env import RobotWorldEnv
        env = RobotWorldEnv(dict(get_config(), bending_limit_deg=0, bending_reward_weight=2))
        self.addCleanup(env.close)
        env.reset(options={"start_torque": [0.04, 0, 0, 0], "target_pos": [0, 0, .4]})
        _, reward, _, _, info = env.step([-.2, -1, -1, -1])
        penalty = -2 * np.sum(np.deg2rad(info["module_angles_deg"]) ** 2)
        self.assertLess(penalty, 0)
        self.assertAlmostEqual(info["rewards"]["bending_reward"], penalty)
        self.assertAlmostEqual(reward, sum(info["rewards"].values()))

    def test_invalid_settings(self):
        model, _ = load_robot("continuums_robot.xml")
        for limit, weight in ((-1, 1), (181, 1), (np.nan, 1), (45, -1), (45, np.inf)):
            with self.subTest(limit=limit, weight=weight), self.assertRaises(ValueError):
                ModuleBending(model, limit, weight)


if __name__ == "__main__":
    unittest.main()
