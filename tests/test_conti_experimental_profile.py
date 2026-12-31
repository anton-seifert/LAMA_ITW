"""Targeted mechanical checks for the opt-in four-module glass trial."""

from dataclasses import replace
import math
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robots.conti.experimental_profile import (
    apply_profile_forces,
    axial_nonlinear_restoring_force,
    axial_restoring_force,
    generate_profile_xml,
    make_four_local_axial_model,
    make_model,
    module_extension_m,
    snapshot,
    step,
    step_four_local_axial,
)


class ExperimentalProfileTests(unittest.TestCase):
    def test_viewer_axial_correction_is_local_and_symmetric(self):
        model, data, profile = make_four_local_axial_model()
        slides = profile._slide_coordinates[0]
        for sign in (-1, 1):
            for positions_mm, expected in (((4, 4, 4), (1.08, 1.08, 1.08)),
                                           ((1, 10, 1), (0, 370.44, 0))):
                with self.subTest(sign=sign, positions_mm=positions_mm):
                    mujoco.mj_resetData(model, data)
                    for (qpos, _), position_mm in zip(slides, positions_mm, strict=True):
                        data.qpos[qpos] = sign * position_mm / 1000
                    data.ctrl[:] = 0.12
                    step_four_local_axial(model, data, profile, nstep=1)
                    forces = np.zeros(model.nv)
                    for (_, dof), force in zip(slides, expected, strict=True):
                        forces[dof] = -sign * force
                    np.testing.assert_allclose(data.qfrc_applied, forces, atol=1e-12)
                    mujoco.mj_resetData(model, data)
                    np.testing.assert_array_equal(data.ctrl, 0)

    def test_viewer_ramp_and_load_changes_match_inline_reference(self):
        model, data, profile = make_four_local_axial_model()
        reference, expected, _ = make_model()
        for module, stiffness in enumerate((0.8307888029396937, 0.7105258686264625,
                                             0.5902629343132312, 0.47), 1):
            for element in range(1, 4):
                for axis in ("x", "y"):
                    joint = reference.joint(f"seg{module}_elem{element}_bend_{axis}")
                    joint.stiffness[:] = 3 * stiffness
                    reference.dof_damping[joint.dofadr[0]] = 0.027

        slides = [reference.joint(j) for j in range(reference.njnt)
                  if reference.joint(j).type[0] == mujoco.mjtJoint.mjJNT_SLIDE]
        np.testing.assert_array_equal(model.jnt_stiffness, reference.jnt_stiffness)
        np.testing.assert_allclose(model.dof_damping, reference.dof_damping, rtol=0, atol=4e-18)
        np.testing.assert_array_equal([joint.stiffness[0] for joint in slides], 1260)
        saw_progression = False
        loads = [(torque, 0, 0, 0) for torque in np.linspace(0, .12, 21)]
        loads += [(0, .12, 0, 0)] * 20 + [(0, 0, 0, 0)] * 20
        for load in loads:
            data.ctrl[:] = expected.ctrl[:] = load
            step_four_local_axial(model, data, profile, nstep=100)
            for _ in range(100):
                for joint in slides:
                    displacement = expected.qpos[joint.qposadr[0]]
                    over_knee = max(abs(displacement) - .003, 0)
                    expected.qfrc_applied[joint.dofadr[0]] = -math.copysign(
                        1.08e9 * over_knee**3, displacement)
                    saw_progression |= over_knee > 0
                mujoco.mj_step(reference, expected)
            np.testing.assert_allclose(data.qpos, expected.qpos, rtol=0, atol=1e-12)
            np.testing.assert_allclose(data.qvel, expected.qvel, rtol=0, atol=1e-10)
        self.assertTrue(saw_progression)

    def test_exact_initial_length_no_stops_and_operating_limit(self):
        model, data, profile = make_model()
        slide_ids = [
            joint_id for joint_id in range(model.njnt)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or "")
            .endswith("_compression")]
        self.assertEqual(len(slide_ids), 12)
        self.assertEqual(profile.module_length_m, 0.1)
        self.assertTrue(all(not model.jnt_limited[joint_id] for joint_id in slide_ids))
        self.assertTrue(all(model.jnt_margin[joint_id] == 0.0 for joint_id in slide_ids))
        np.testing.assert_array_equal(model.qpos0, np.zeros(model.nq))
        np.testing.assert_allclose(model.actuator_ctrlrange, [[0.0, 0.2]] * 4)
        boundaries = [data.site(f"boundary_{i}_center").xpos for i in range(5)]
        np.testing.assert_allclose(np.diff(np.asarray(boundaries), axis=0)[:, 2],
                                   [profile.module_length_m] * 4, atol=1e-10)
        root = ET.fromstring(generate_profile_xml(profile))
        slides = [joint for joint in root.findall(".//joint")
                  if (joint.get("name") or "").endswith("_compression")]
        self.assertEqual(len(slides), 12)
        for slide in slides:
            self.assertEqual(slide.get("limited"), "false")
            self.assertNotIn("range", slide.attrib)
            self.assertEqual(slide.get("ref"), "0")
            self.assertEqual(slide.get("springref"), "0")
            self.assertEqual(slide.get("margin"), "0")
        self.assertIn("direct mj_step omits them", root.find(
            "./custom/text[@name='experimental_runtime']").get("data"))

    def test_optional_boundary_imu_is_validated_and_keeps_tcp_first(self):
        model, _, _ = make_model(imu_boundary=2)
        self.assertEqual(model.nsensor, 4)
        sensor_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
                        for i in range(model.nsensor)]
        self.assertEqual(sensor_names, ["accel", "gyro", "accel_arm", "gyro_arm"])
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        boundary_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "boundary_2_center")
        self.assertEqual(model.sensor_objid.tolist(), [tcp_id, tcp_id, boundary_id, boundary_id])
        for invalid in (0, 4, True, 1.5):
            with self.subTest(imu_boundary=invalid):
                with self.assertRaises(ValueError):
                    make_model(imu_boundary=invalid)

    def test_axial_force_is_odd_and_piecewise_symmetric(self):
        model, data, profile = make_model()
        for extension in (0.0, 0.005, 0.009, 0.012, 0.0307):
            self.assertAlmostEqual(axial_restoring_force(extension, profile),
                                   -axial_restoring_force(-extension, profile), places=11)
            self.assertAlmostEqual(axial_nonlinear_restoring_force(extension, profile),
                                   -axial_nonlinear_restoring_force(-extension, profile),
                                   places=11)
        self.assertEqual(axial_nonlinear_restoring_force(0.009, profile), 0.0)
        self.assertEqual(axial_nonlinear_restoring_force(-0.009, profile), 0.0)

    def test_profile_force_maps_module_sum_to_each_slide_dof(self):
        model, data, profile = make_model()
        for sign in (-1.0, 1.0):
            data.qpos[:] = model.qpos0
            module_slides = profile._slide_coordinates[0]
            for qpos, _ in module_slides:
                data.qpos[qpos] = sign * 0.020 / profile.elements_per_module
            mujoco.mj_forward(model, data)
            apply_profile_forces(model, data, profile)
            expected = axial_nonlinear_restoring_force(sign * 0.020, profile)
            np.testing.assert_allclose([data.qfrc_applied[dof] for _, dof in module_slides],
                                       [expected] * profile.elements_per_module, atol=1e-12)

    def test_45_degree_threshold_is_soft_reward_only(self):
        model, data, profile = make_model()
        for qpos, _, axis in profile._bend_coordinates[0]:
            if axis == "y":
                data.qpos[qpos] = math.radians(50.0) / profile.elements_per_module
        mujoco.mj_forward(model, data)
        sample = snapshot(model, data, profile)
        self.assertGreater(sample["module_bend_deg"][0], 45.0)
        self.assertTrue(sample["reward_exceeded"][0])
        expected = -100.0 * math.radians(5.0) ** 2
        self.assertAlmostEqual(sample["bend_reward_penalty"], expected, places=10)
        bend_ids = [
            joint_id for joint_id in range(model.njnt)
            if "_bend_" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or "")]
        self.assertTrue(all(not model.jnt_limited[joint_id] for joint_id in bend_ids))

    def test_small_free_bend_returns_toward_upright(self):
        model, data, profile = make_model()
        per_element = math.radians(2.0) / (
            profile.module_count * profile.elements_per_module)
        for bends in profile._bend_coordinates:
            for qpos, _, axis in bends:
                if axis == "y":
                    data.qpos[qpos] = per_element
        mujoco.mj_forward(model, data)
        initial_x = abs(float(data.site("tcp").xpos[0]))
        step(model, data, profile, nstep=round(1.0 / model.opt.timestep))
        mujoco.mj_forward(model, data)
        final_x = abs(float(data.site("tcp").xpos[0]))
        self.assertLess(final_x, initial_x * 0.5)
        self.assertFalse(data.warning.number.any())
        self.assertTrue(np.isfinite(data.qpos).all())

    def test_tendon_load_then_release_recovers_gravity_equilibrium(self):
        model, data, profile = make_model()
        steps_per_second = round(1.0 / model.opt.timestep)
        step(model, data, profile, nstep=steps_per_second, control=(0, 0, 0, 0))
        mujoco.mj_forward(model, data)
        baseline = np.asarray(module_extension_m(data, model, profile))

        step(model, data, profile, nstep=steps_per_second, control=(0.01,) * 4)
        mujoco.mj_forward(model, data)
        loaded = np.asarray(module_extension_m(data, model, profile))
        self.assertTrue(np.all(loaded < baseline - 0.003))

        step(model, data, profile, nstep=2 * steps_per_second, control=(0, 0, 0, 0))
        mujoco.mj_forward(model, data)
        released = np.asarray(module_extension_m(data, model, profile))
        np.testing.assert_allclose(released, baseline, atol=1e-5)
        self.assertFalse(data.warning.number.any())
        self.assertTrue(np.isfinite(data.qpos).all())

    def test_profile_rejects_empty_gravity_and_nonfinite_damping(self):
        _, _, profile = make_model()
        with self.assertRaises(ValueError):
            replace(profile, gravity_m_s2=()).validate()
        with self.assertRaises(ValueError):
            replace(profile, bending_damping_nm_s_per_rad=float("nan")).validate()


if __name__ == "__main__":
    unittest.main()
