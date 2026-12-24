"""Sensor selection and motor units for current and archived actors."""

import tempfile
from pathlib import Path
import unittest

import mujoco
import numpy as np

from robots.conti.config_baseline import get_config
from robots.conti.env import RobotWorldEnv
from robots.conti.observations import ObservationLayout
from shared.paths import project_path


class ContiObservationTests(unittest.TestCase):
    def test_reference_is_not_reset_pose_and_torque_is_applied(self):
        env = RobotWorldEnv(get_config())
        self.addCleanup(env.close)
        case = {"start_torque": [0.02, 0, 0, 0], "target_pos": [.1, .2, .4]}
        obs, _ = env.reset(seed=19, options=case)
        self.assertEqual(sum(v.size for v in obs.values()), 21)
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_allclose(env.layout.home_angles_rad, -60)
        np.testing.assert_allclose(obs["agent"][:4], env.data.actuator_length + 60, atol=1e-6)
        self.assertGreater(np.linalg.norm(obs["agent"][:4]), .1)
        np.testing.assert_allclose(obs["agent"][4:8], env.data.actuator_velocity)
        np.testing.assert_allclose(obs["agent"][8:], case["start_torque"])
        obs, *_ = env.step([-1, 0, .5, 1])
        np.testing.assert_allclose(obs["agent"][8:], [0, .05, .075, .1])
        np.testing.assert_allclose(obs["sensors"], env.data.sensordata)
        obs["agent"][:] = 1
        self.assertEqual(env.data.ctrl[0], 0.)

    def test_extra_site_and_reordered_sensors(self):
        config = get_config()
        xml = project_path(config["robot_model_path"]).read_text()
        # Test fixture only. No physical mounting location has been selected.
        xml = xml.replace('<sensor>', '''<sensor>
            <gyro name="secondary_g" site="s31"/>
            <magnetometer site="s31"/>
            <accelerometer name="secondary_a" site="s31"/>''')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dual.xml"
            path.write_text(xml)
            env = RobotWorldEnv(dict(config, robot_model_path=str(path), observation_mode="dual_imu"))
            self.addCleanup(env.close)
            obs, _ = env.reset(seed=71)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(sum(v.size for v in obs.values()), 27)
            expected = np.concatenate([env.data.sensor(name).data
                                       for name in ("accel", "gyro", "secondary_a", "secondary_g")])
            np.testing.assert_allclose(obs["sensors"], expected)
            single = ObservationLayout(env.model, config)
            np.testing.assert_allclose(single.read(env.data, env.last_action)[1], expected[:6])

    def test_legacy_and_configuration_errors(self):
        model = mujoco.MjModel.from_xml_path(str(project_path(get_config()["robot_model_path"])))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        legacy = ObservationLayout(model, {})
        agent, sensors = legacy.read(data, np.arange(4))
        self.assertEqual((len(agent), len(sensors)), (16, 6))
        np.testing.assert_array_equal(agent[12:], np.arange(4))
        for mode, home in [("dual_imu", None), ("bad", None), ("single_imu", [0, 1]),
                           ("single_imu", [0, 1, 2, np.inf])]:
            with self.subTest(mode=mode, home=home), self.assertRaises(ValueError):
                ObservationLayout(model, {"observation_mode": mode, "home_angles_rad": home})
        layout = ObservationLayout(model, {"observation_mode": "single_imu", "home_angles_rad": [-61] * 4})
        np.testing.assert_allclose(layout.read(data, np.zeros(4))[0][:4], 1)
