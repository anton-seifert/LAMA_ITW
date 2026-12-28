"""Regression tests for the five-module RL operating point."""

from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from robots.conti.arm import add_targets, arm_config, pilot_config, TORQUE_NM
from robots.conti.arm_check import stress
from robots.conti.config_baseline import get_config
from robots.conti.diagnostics import generate_diagnostics
from robots.conti.env import RobotWorldEnv
from robots.conti.model_generator import generate_xml
from robots.conti.runtime import make_envs, snapshot_xml
from robots.conti.test_set import load_cases


class ArmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.base = get_config()
        self.config = arm_config(self.base, self.folder / "arm.xml")

    def reference(self):
        # These historical stress and pose thresholds were measured at 10 mN·m.
        params = Path(__file__).resolve().parents[1] / "robots/conti/arm_reference.json"
        return arm_config(self.base, self.folder / "reference.xml", parameters=params)

    def test_trial_and_soft_limits(self):
        with RobotWorldEnv(self.config) as env:
            m, d = env.model, env.data
            self.assertEqual((m.nv, env.frame_skip), (45, 100))
            self.assertFalse(m.jnt_limited[m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE].any())
            self.assertTrue(m.jnt_limited[m.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE].all())
            # Equal and opposite bends in separate modules must both contribute.
            for i, angle in enumerate([50, -50, 45, 0, 0], 1):
                for j in range(1, 4):
                    d.joint(f"seg{i}_elem{j}_bend_y").qpos[0] = np.deg2rad(angle / 3)
            mujoco.mj_forward(m, d)
            angles, penalty = env.bending.measure(d)
            np.testing.assert_allclose(angles, [50, 50, 45, 0, 0], atol=1e-10)
            self.assertAlmostEqual(penalty, -200 * np.deg2rad(5) ** 2)
        with RobotWorldEnv(self.reference()) as env:
            result = stress(env, 786321)
            self.assertTrue(result["passed"], result)
            self.assertEqual(result["max_control_torque_nm"], .01)
            self.assertEqual(result["peak_extension_um"], 0.)
            self.assertLess(result["peak_compression_mm"], 17.)

    def test_command_saturation_snapshot_and_dual_imu(self):
        with self.assertRaisesRegex(ValueError, "operating_limit_nm"):
            RobotWorldEnv(dict(self.base, robot_model_path=self.config["robot_model_path"],
                               max_control_torque_nm=TORQUE_NM + .1))
        for boundary in (0, 5, True, 1.1):
            with self.assertRaisesRegex(ValueError, "imu_boundary"):
                generate_xml(imu_boundary=boundary)
        config = arm_config(self.base, self.folder / "dual.xml", imu_boundary=3)
        snapshot_xml(config, self.folder / "robot.xml")
        model = mujoco.MjModel.from_xml_path(config["robot_model_path"])
        np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], TORQUE_NM)
        self.assertEqual(model.sensor("gyro_arm").objid[0], model.site("boundary_3_center").id)
        with RobotWorldEnv(config) as env:
            options = {"target_pos": [.1, 0, .45], "start_torque": [0] * 4}
            with self.assertRaisesRegex(ValueError, "start_torque"):
                env.reset(options=dict(options, start_torque=[TORQUE_NM + .1] * 4))
            obs, _ = env.reset(seed=33, options=options)
            self.assertEqual(obs["sensors"].shape, (12,))
            obs, reward, _, _, info = env.step([100, -2, 0, 1])
            np.testing.assert_allclose(info["motor_torque_nm"], [TORQUE_NM, 0, TORQUE_NM / 2, TORQUE_NM])
            self.assertTrue(np.isfinite(reward))
            self.assertEqual(len(info["module_angles_deg"]), 5)
            self.assertEqual(len(info["module_compression_m"]), 5)
            self.assertTrue(np.all(info["module_compression_m"] >= 0))
            self.assertNotIn("module_compression_m", obs)
            self.assertAlmostEqual(info["peak_compression_mm"], 1000 * max(info["module_compression_m"]))
            self.assertAlmostEqual(info["peak_bend_deg"], max(info["module_angles_deg"]))
            self.assertAlmostEqual(info["min_tcp_height_m"], info["tcp"][2])
            self.assertTrue(np.isfinite(obs["sensors"]).all())
        self.assertEqual(self.base, get_config() | {"timestamp": self.base["timestamp"]})

    def test_trial_diagnostics_and_suite_separation(self):
        with self.assertRaisesRegex(ValueError, "nominal"):
            load_cases(config=self.config)
        cases = generate_diagnostics(self.reference())["cases"]
        self.assertEqual([r["case_id"] for r in cases], list(range(1, 21)))
        self.assertEqual([r["case_id"] for r in cases if r["initial_distance_m"] < .05], [13, 14])
        self.assertTrue(.045 <= cases[13]["initial_distance_m"] <= .049)
        self.assertTrue(.051 <= cases[18]["initial_distance_m"] <= .055)
        self.assertTrue(cases[-1]["negative_test"])
        self.assertGreater(cases[-1]["target_pos"][2], .55)
        self.assertEqual(cases[16]["start_torque"], cases[17]["start_torque"])
        for row in cases[16:18]:
            np.testing.assert_allclose(row["target_pos"][:2], 0., atol=1e-9)
        self.assertGreater(cases[17]["target_pos"][2] - cases[16]["target_pos"][2], .03)
        self.assertEqual(len({(tuple(r["start_torque"]), tuple(r["target_pos"])) for r in cases}), 20)

    def test_disjoint_reachable_goals(self):
        self.config = self.reference()
        add_targets(self.config)
        train = self.config["training_targets_m"]
        validation = self.config["validation_targets_m"]
        self.assertEqual((len(train), len(validation)), (12, 8))
        self.assertEqual(len(set(map(tuple, train + validation))), 20)
        for training, bank in ((True, train), (False, validation)):
            vec = make_envs(self.config, training=training, seed=10)
            try:
                raw = vec.venv.envs[0].unwrapped
                vec.reset()
                self.assertIn(raw.target_pos.tolist(), bank)
                self.assertGreater(raw.info["best_distance"], .055)
                self.assertEqual(raw.info["reset_attempts"], 1)
                target = raw.target_pos.copy()
                vec.seed(10)
                vec.reset()
                np.testing.assert_equal(target, raw.target_pos)
            finally:
                vec.close()
        pilot_config(self.config)
        self.assertEqual(self.config["timesteps_per_env"] * self.config["n_train_envs"], 8192)
        self.assertEqual(self.base["model_kwargs_PPO"]["n_steps"], 1024)

    def test_validation_rotates_goals_and_restarts_from_seed(self):
        goals = [[x, y, .46] for x in (-.11, .11) for y in (-.07, .07)]
        config = dict(self.config, training_targets_m=[[.08, 0, .47]], validation_targets_m=goals)
        vec = make_envs(config, count=2, seed=1111)
        try:
            vec.reset()
            initial = [env.unwrapped.target_pos.tolist() for env in vec.venv.envs]
            vec.reset()
            other = [env.unwrapped.target_pos.tolist() for env in vec.venv.envs]
            self.assertCountEqual(initial + other, goals)
            vec.seed(1111)
            vec.reset()
            self.assertEqual(initial, [env.unwrapped.target_pos.tolist() for env in vec.venv.envs])
        finally:
            vec.close()
