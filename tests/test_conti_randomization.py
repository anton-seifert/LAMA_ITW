"""Randomization is training-only, reproducible and independent of episode duration."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np

from robots.conti.arm import arm_config, TORQUE_NM
from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.randomization import METRICS, NOISE, RandomizedTrainingEnv, load_spec, validate
from robots.conti.runtime import make_envs

START = {"start_torque": [0., 0., 0., 0.], "target_pos": [.08, 0., .45]}


def identity():
    spec = dict(load_spec(), motor_gain=[1, 1], mass_scale=[1, 1],
                bending_scale=[1, 1], axial_scale=[1, 1])
    spec.update(dict.fromkeys(NOISE, 0.))
    return spec


class DomainTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.base = dict(get_config(), randomization=load_spec())

    def test_strict_schema(self):
        for values in (dict(version=True), dict(motor_gain=[.9, 1.01]), dict(mass_scale=[0, 1]),
                       dict(payload_kg=[-.1, .1]), dict(bending_scale=[2, 1]),
                       dict(accel_std_m_s2=np.inf), dict(gyro_std_rad_s=True), dict(x=1),
                       dict(encoder_std_rad=-.1), dict(axial_scale=[np.nan, 1])):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate(dict(load_spec(), **values))
        with self.assertRaisesRegex(ValueError, "point payload"):
            RandomizedTrainingEnv(dict(self.base, randomization=dict(load_spec(), payload_kg=[0, .001])))

    def test_repeatable_no_compounding_independent_streams(self):
        with RandomizedTrainingEnv(self.base) as env:
            first, a = env.reset(seed=911, options=START)
            masses = env.model.body_mass.copy()
            for _ in range(5):
                env.step([0., 0., 0., 0.])
            _, b = env.reset(options=START)
            again, c = env.reset(seed=911, options=START)
            np.testing.assert_array_equal(masses, env.model.body_mass)
            for key in first:
                np.testing.assert_array_equal(first[key], again[key])
            _, d = env.reset(options=START)
            for key in METRICS:
                self.assertEqual(a[key], c[key])
                self.assertEqual(b[key], d[key])
            self.assertNotEqual(a["domain_motor_gain"], b["domain_motor_gain"])
            masses[0] = 0
            moving = env.model.body_dofnum > 0
            np.testing.assert_allclose(env.model.body_mass[moving],
                                       masses[moving] * b["domain_mass_scale"] / a["domain_mass_scale"])
            np.testing.assert_array_equal(masses[~moving], env.model.body_mass[~moving])

    def test_noise_and_gains_keep_command_and_target_exact(self):
        config = arm_config(self.base, self.folder / "arm.xml", imu_boundary=3)
        spec = dict(load_spec(), motor_gain=[.95, .95], mass_scale=[1.02, 1.02],
                    bending_scale=[1.01, 1.01], axial_scale=[.99, .99], payload_kg=[.001, .001])
        config["randomization"] = spec
        with RobotWorldEnv(config) as clean, RandomizedTrainingEnv(config) as env:
            env.reset(seed=9, options=START)
            m = env.model
            tip = m.site("tcp").bodyid[0]
            self.assertAlmostEqual(m.body_mass[tip], clean.model.body_mass[tip] * 1.02 + .001)
            moving = m.body_dofnum > 0
            np.testing.assert_allclose(m.body_inertia[moving], clean.model.body_inertia[moving] * 1.02)
            slide = m.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE
            np.testing.assert_allclose(m.jnt_stiffness[slide], clean.model.jnt_stiffness[slide] * .99)
            np.testing.assert_allclose(m.jnt_stiffness[~slide], clean.model.jnt_stiffness[~slide] * 1.01)
            obs, _, _, _, info = env.step([2., 2., 2., 2.])
            motor, imu = env.layout.read(env.data, env.last_action)
            np.testing.assert_array_equal(obs["target"], START["target_pos"])
            np.testing.assert_allclose(obs["agent"][8:], TORQUE_NM)
            np.testing.assert_allclose(env.data.actuator_force, .95 * TORQUE_NM)
            np.testing.assert_allclose(info["motor_torque_nm"], TORQUE_NM)
            self.assertTrue(np.all(obs["agent"][:8] != motor[:8]))
            self.assertEqual(len(obs["sensors"]), 12)
            self.assertTrue(np.all(obs["sensors"] != imu))
            self.assertTrue(env.observation_space.contains(obs))

    def test_validation_replay_and_training_dispatch(self):
        plain = make_envs(get_config(), training=True, seed=64)
        train = make_envs(self.base, training=True, seed=64, count=2)
        self.addCleanup(plain.close)
        self.addCleanup(train.close)
        self.assertIs(type(plain.venv.envs[0].unwrapped), RobotWorldEnv)
        train.reset()
        workers = [item.unwrapped for item in train.venv.envs]
        self.assertNotEqual(workers[0].info["domain_motor_gain"], workers[1].info["domain_motor_gain"])
        path = self.folder / "stats.pkl"
        train.save(path)
        for stats in (None, path):
            vec = make_envs(self.base, seed=64, stats=stats)
            try:
                raw = vec.venv.envs[0].unwrapped
                self.assertIs(type(raw), RobotWorldEnv)
                vec.reset()
                self.assertFalse(any(key in raw.info for key in METRICS))
                np.testing.assert_array_equal(raw.model.actuator_gainprm[:, 0], np.ones(4))
                self.assertFalse(vec.training)
            finally:
                vec.close()

    def test_identity_matches_unmodified_policy_inputs(self):
        with RobotWorldEnv(self.base) as ref, RandomizedTrainingEnv(
                dict(self.base, randomization=identity())) as env:
            for instance in (ref, env):
                instance.reset(seed=129)
            np.testing.assert_array_equal(ref.data.ctrl, env.data.ctrl)
            np.testing.assert_array_equal(ref.target_pos, env.target_pos)
            for action in ([.4, .9, .1, -.4], [-1., -1., -1., -1.]):
                expected = ref.step(action)
                actual = env.step(action)
                for key in expected[0]:
                    np.testing.assert_allclose(expected[0][key], actual[0][key], atol=1e-8)
                self.assertEqual(expected[1:4], actual[1:4])
