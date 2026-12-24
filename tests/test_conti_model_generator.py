"""Mechanical regressions for generated models, independently of RL training."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robots.conti.model_generator import RobotParameters, generate_xml


def one_segment(elements):
    values = asdict(RobotParameters())
    for name, value in values.items():
        if isinstance(value, list) and len(value) == 5:
            values[name] = value[:1]
    values.update(elements_per_segment=[elements], routing_radii_m=[0.025] * 2,
                  gravity_m_s2=[0, 0, 0])
    return RobotParameters(**values)


def compile_model(parameters=None):
    model = mujoco.MjModel.from_xml_string(generate_xml(parameters))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def compression_coordinates(model):
    joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)
    return model.jnt_qposadr[joints]


class ParametricModelTests(unittest.TestCase):
    def test_dimensions_mass_and_boundary_routing(self):
        p = RobotParameters()
        model, data = compile_model(p)
        self.assertEqual(model.nu, 4)
        self.assertEqual(model.nv, 3 * sum(p.elements_per_segment))
        self.assertEqual(model.nq, model.nv)
        self.assertEqual(model.nsensordata, 6)
        np.testing.assert_allclose(data.site("tcp").xpos,
                                   [0, 0, sum(p.lengths_m) - 5 * p.axial_stop_margin_m], atol=1e-12)
        for segment, mass in enumerate(p.masses_kg, 1):
            ids = [b for b in range(model.nbody) if model.body(b).name.startswith(f"seg{segment}_")]
            self.assertAlmostEqual(model.body_mass[ids].sum(), mass)
        xml = ET.fromstring(generate_xml(p))
        for tendon in range(1, 5):
            route = xml.find(f"tendon/spatial[@name='drive_{tendon}']")
            self.assertEqual([s.get("site") for s in route],
                             [f"guide_{boundary}_{tendon}" for boundary in range(6)])
        self.assertEqual(len(xml.findall(".//site[@name='guide_0_1']")), 1)
        np.testing.assert_allclose(model.actuator_gear[:, 0], -100)
        np.testing.assert_allclose(model.actuator_ctrlrange, [[0, 4.6]] * 4)
        np.testing.assert_array_equal(model.jnt_limited, model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)

    def test_module_can_bend_past_reward_threshold(self):
        p = one_segment(5)
        model, data = compile_model(p)
        torque = p.bending_stiffness_nm_per_rad[0] * np.deg2rad(50)
        data.xfrc_applied[model.site("tcp").bodyid[0], 3] = torque
        mujoco.mj_step(model, data, nstep=round(1.5 / model.opt.timestep))
        mujoco.mj_forward(model, data)
        from robots.conti.bending import ModuleBending
        angles, penalty = ModuleBending(model, 45, 1).measure(data)
        self.assertAlmostEqual(angles[0], 50, places=3)
        self.assertAlmostEqual(penalty, -np.deg2rad(5) ** 2, places=6)
        self.assertFalse(data.warning.number.any())

    def test_axial_calibration_and_discretization(self):
        for n in (1, 3, 5, 10):
            with self.subTest(elements=n):
                model, data = compile_model(one_segment(n))
                tip = model.site("tcp").bodyid[0]
                data.xfrc_applied[tip, 2] = -0.5 * 9.81
                mujoco.mj_step(model, data, nstep=round(1 / model.opt.timestep))
                mujoco.mj_forward(model, data)
                self.assertFalse(data.warning.number.any())
                self.assertAlmostEqual(data.site("tcp").xpos[2], 0.09, delta=1e-6)
                np.testing.assert_allclose(data.qpos[compression_coordinates(model)], -0.01 / n, atol=1e-6)

    def test_bending_calibration_and_discretization(self):
        for n in (1, 3, 5, 10):
            for axis in (0, 1):
                with self.subTest(elements=n, axis=axis):
                    p = one_segment(n)
                    model, data = compile_model(p)
                    tip = model.site("tcp").bodyid[0]
                    moment = 0.02
                    data.xfrc_applied[tip, 3 + axis] = moment
                    mujoco.mj_step(model, data, nstep=round(1.5 / model.opt.timestep))
                    self.assertFalse(data.warning.number.any())
                    angle = data.qpos[axis::3].sum()
                    self.assertAlmostEqual(angle, moment / p.bending_stiffness_nm_per_rad[0], delta=1e-5)

    def test_motor_tension_produces_calibrated_compression(self):
        model, data = compile_model(one_segment(5))
        # Four identical tensions totaling 4.905 N, no gravity or bending.
        data.ctrl[:] = 4.905 / 4 * 0.01
        mujoco.mj_step(model, data, nstep=round(1 / model.opt.timestep))
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.site("tcp").xpos, [0, 0, 0.09], atol=1e-6)
        np.testing.assert_allclose(data.actuator_force * model.actuator_gear[:, 0], [-4.905 / 4] * 4)
        self.assertFalse(data.warning.number.any())

    def test_mixed_segment_parameters(self):
        p = RobotParameters(
            lengths_m=[0.08, 0.12], masses_kg=[0.02, 0.04], elements_per_segment=[2, 6],
            bending_stiffness_nm_per_rad=[0.1, 0.3], axial_stiffness_n_per_m=[300, 900],
            bending_damping_nm_s_per_rad=[0.01, 0.02], axial_damping_n_s_per_m=[5, 8],
            max_compression_m=[0.02, 0.03], max_bend_deg=[40, 50], routing_radii_m=[0.02, 0.025, 0.03],
            gravity_m_s2=[0, 0, 0])
        model, data = compile_model(p)
        self.assertTrue(model.jnt_limited.all())  # Opt-in legacy ranges still work.
        data.xfrc_applied[model.site("tcp").bodyid[0], 2] = -3
        mujoco.mj_step(model, data, nstep=round(1.5 / model.opt.timestep))
        for i, n in enumerate(p.elements_per_segment):
            coords = [model.joint(f"seg{i+1}_elem{e}_compression").qposadr[0] for e in range(1, n+1)]
            self.assertAlmostEqual(-data.qpos[coords].sum(), 3 / p.axial_stiffness_n_per_m[i], delta=1e-6)

    def test_custom_values_do_not_claim_reference_calibration(self):
        p = RobotParameters()
        p.axial_stiffness_n_per_m[1] = 900
        root = ET.fromstring(generate_xml(p))
        note = root.find("./custom/text[@name='calibration']").get("data")
        self.assertIn("0.0029 Nm/deg", note)
        self.assertNotIn("500g", note)
        self.assertIn("Axial: custom", note)

    def test_upright_trial_recovers_after_small_tilt(self):
        path = Path(__file__).resolve().parents[1] / "robots/conti/segment_parameters_upright_trial.json"
        p = RobotParameters(**json.loads(path.read_text()))
        root = ET.fromstring(generate_xml(p))
        note = root.find("./custom/text[@name='calibration']").get("data")
        self.assertIn("Bending: custom", note)
        self.assertNotIn("0.0029 Nm/deg", note)
        self.assertIn("500g", note)
        model, data = compile_model(p)
        data.qpos[0] = 1e-4
        mujoco.mj_forward(model, data)
        initial = np.linalg.norm(data.site("tcp").xpos[:2])
        self.assertGreater(initial, 4e-5)
        mujoco.mj_step(model, data, nstep=round(1.0 / model.opt.timestep))
        mujoco.mj_forward(model, data)
        self.assertLess(np.linalg.norm(data.site("tcp").xpos[:2]), initial / 10)
        self.assertGreater(data.site("tcp").xpos[2], 0.49)
        self.assertFalse(data.warning.number.any())

    def test_motor_load_release_and_no_extension(self):
        cases = [np.zeros(4), np.full(4, 4.6), np.zeros(4)]
        cases += [np.eye(4)[i] * 4.6 for i in range(4)]
        cases += [np.array([4.6, 0, 4.6, 0]), np.array([0, 4.6, 0, 4.6]), np.zeros(4)]
        self._check_loading(cases, 0.2)

    def test_rapid_diagonal_reversals_and_release(self):
        # Combined-axis switching can excite slide modes missed by long single pulls.
        cases = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1],
                          [0, 0, 0, 0], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0], [0, 0, 0, 0]])
        self._check_loading(cases * 4.6, 0.01)

    def _check_loading(self, cases, duration):
        model, data = compile_model()
        coordinates = compression_coordinates(model)
        peak_extension = 0.0
        for controls in cases:
            data.ctrl[:] = controls
            for _ in range(round(duration / model.opt.timestep)):
                mujoco.mj_step(model, data)
                self.assertTrue(np.isfinite(data.qpos).all())
                self.assertTrue(np.isfinite(data.qvel).all())
                self.assertFalse(data.warning.number.any())
                # Test every element at every physics step: an unchanged tip
                # height could hide extension of some cells and bending of others.
                peak_extension = max(peak_extension, float(data.qpos[coordinates].max()))
        self.assertLessEqual(peak_extension, 1e-5, f"Axial extension {peak_extension} m exceeds 10 micrometres")

    def test_bent_shortening_follows_local_axis(self):
        model, data = compile_model(one_segment(1))
        data.qpos[:] = [0.25, -0.2, -0.01]
        mujoco.mj_forward(model, data)
        endpoint = data.site("tcp").xpos
        self.assertAlmostEqual(np.linalg.norm(endpoint), 0.09, places=10)
        direction = data.body("seg1_elem1_bend").xmat.reshape(3, 3)[:, 2]
        np.testing.assert_allclose(endpoint, 0.09 * direction, atol=1e-12)

    def test_existing_environment_contract(self):
        from robots.conti.config_baseline import get_config
        from robots.conti.env import RobotWorldEnv

        config = get_config()
        config["robot_model_path"] = "assets/continuum_parametric.xml"
        env = RobotWorldEnv(config)
        try:
            obs, _ = env.reset(seed=12, options={"start_torque": [0] * 4,
                                                "target_pos": [0.1, 0, 0.4]})
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(env.frame_skip, 2000)
            start = env.data.time
            for _ in range(5):
                obs, reward, _, _, _ = env.step(np.full(4, 0.002, dtype=np.float32))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(env.data.warning.number.any())
            self.assertAlmostEqual(env.data.time - start, 0.05)
        finally:
            env.close()

    def test_invalid_parameters(self):
        invalid = [dict(masses_kg=[0.028]), dict(masses_kg=[-1] * 5),
                   dict(axial_stiffness_n_per_m=[float("nan")] * 5),
                   dict(elements_per_segment=[2.5] * 5), dict(elements_per_segment=[True] * 5),
                   dict(max_compression_m=[0.1] * 5), dict(routing_radii_m=[0.025] * 5),
                   dict(bending_damping_nm_s_per_rad=[-0.1] * 5), dict(timestep_s=0),
                   dict(lengths_m=[]), dict(gravity_m_s2=[0, 0])]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                generate_xml(RobotParameters(**values))

    def test_cli_and_checked_in_artifacts(self):
        root = Path(__file__).resolve().parents[1]
        config = root / "robots/conti/segment_parameters.json"
        expected = generate_xml(RobotParameters(**json.loads(config.read_text())))
        self.assertEqual((root / "assets/continuum_parametric.xml").read_text(), expected)
        # Invoke from a different cwd: inputs/outputs are explicit CLI paths.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "robot.xml"
            subprocess.run([sys.executable, str(root / "robots/conti/model_generator.py"),
                            "--parameters", str(config), "--output", str(output)], cwd=directory, check=True)
            self.assertEqual(output.read_text(), expected)
            mujoco.MjModel.from_xml_path(str(output))


if __name__ == "__main__":
    unittest.main()
