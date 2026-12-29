from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from robots.conti import experimental_profile
from robots.conti.warp_backend_contract import load_modular_model


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "robots/conti/profiles/four_module_glass_trial.json"
HAS_WARP = (importlib.util.find_spec("mujoco_warp") is not None
            and importlib.util.find_spec("warp") is not None)


def _write_five_module_profile(folder: Path) -> Path:
    payload = json.loads(PROFILE.read_text(encoding="utf-8"))
    payload["profile_id"] = "five_module_heterogeneous_test"
    payload["module_count"] = 5
    payload["segments"] = [
        {"id": "proximal", "modules": [
            {"elements_per_module": 2, "module_length_m": 0.08,
             "axial_cubic_stiffness_n_per_m3": 80000000.0,
             "axial_knee_m": 0.001, "bending_k0_nm_per_rad": 0.55},
            {"elements_per_module": 1, "module_length_m": 0.09,
             "bending_k0_nm_per_rad": 0.60},
        ]},
        {"id": "distal", "modules": [
            {"elements_per_module": 3, "module_length_m": 0.12,
             "axial_cubic_stiffness_n_per_m3": 120000000.0,
             "axial_knee_m": 0.002},
            {"elements_per_module": 2, "module_mass_kg": 0.035,
             "bending_theta0_rad": 0.11},
            {"elements_per_module": 1},
        ]},
    ]
    path = folder / "five_module_heterogeneous.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class ModularBackendProfileTests(unittest.TestCase):
    def test_dual_imu_override_keeps_mechanics_and_changes_sensor_xml(self):
        api, model, profile, identity = load_modular_model(PROFILE)
        dual_api, dual_model, dual_profile, dual_identity = load_modular_model(
            PROFILE, imu_boundary=2)
        legacy_model, legacy_data, legacy_profile = experimental_profile.make_model(
            PROFILE, imu_boundary=2)

        self.assertEqual((model.nq, model.nv, model.nu), (36, 36, 4))
        self.assertEqual((dual_model.nq, dual_model.nv, dual_model.nu),
                         (identity.nq, identity.nv, identity.nu))
        self.assertEqual(model.nsensordata, 6)
        self.assertEqual(dual_model.nsensordata, 12)
        self.assertEqual(dual_profile.imu_boundary, 2)
        self.assertNotEqual(identity.xml_sha256, dual_identity.xml_sha256)
        self.assertEqual(api.generate_profile_xml(profile),
                         dual_api.mechanics_xml_without_optional_imu(dual_profile))
        self.assertEqual(dual_api.generate_profile_xml(dual_profile),
                         experimental_profile.generate_profile_xml(
                             legacy_profile, imu_boundary=2))
        dual_data = mujoco.MjData(dual_model)
        for qpos_index, _dof in dual_profile._slide_coordinates[0]:
            dual_data.qpos[qpos_index] += 0.003
            legacy_data.qpos[qpos_index] += 0.003
        dual_api.apply_profile_forces(dual_model, dual_data, dual_profile)
        experimental_profile.apply_profile_forces(legacy_model, legacy_data, legacy_profile)
        np.testing.assert_array_equal(dual_data.qfrc_applied, legacy_data.qfrc_applied)
        mujoco.mj_forward(dual_model, dual_data)
        mujoco.mj_forward(legacy_model, legacy_data)
        self.assertEqual(dual_api.snapshot(dual_model, dual_data, dual_profile),
                         experimental_profile.snapshot(legacy_model, legacy_data,
                                                       legacy_profile))

    def test_invalid_imu_boundaries_are_rejected(self):
        for boundary in (0, 4, 5, True, 1.5):
            with self.subTest(boundary=boundary), self.assertRaises(ValueError):
                load_modular_model(PROFILE, imu_boundary=boundary)

    def test_segment_profile_loads_mixed_modules_and_boundary_four(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_five_module_profile(Path(directory))
            api, model, profile, identity = load_modular_model(path, imu_boundary=4)

        self.assertEqual(identity.module_count, 5)
        self.assertEqual((model.nq, model.nv, model.nu, model.nsensordata),
                         (27, 27, 4, 12))
        self.assertEqual(profile.module_values("elements_per_module"), (2, 1, 3, 2, 1))
        self.assertEqual(profile.module_segment_ids,
                         ("proximal", "proximal", "distal", "distal", "distal"))
        self.assertEqual(profile.imu_boundary, 4)
        self.assertIn("robots.conti.modular_profile.step", api.generate_profile_xml(profile))


@unittest.skipUnless(HAS_WARP, "optional MuJoCo-Warp dependencies are unavailable")
class ModularBackendDeviceTests(unittest.TestCase):
    def test_masked_reset_refreshes_torch_views_and_bend_angles(self):
        import torch

        from robots.conti.warp_backend_contract import create_modular_backends

        _cpu, backend = create_modular_backends(PROFILE, worlds=2, warp_device="cpu")
        state = backend.step_policy_torch(torch.zeros((2, 4), dtype=torch.float32))
        before_qpos = state["qpos"].clone()
        before_time = state["time"].clone()

        qpos = torch.as_tensor(np.tile(backend.model.qpos0, (2, 1)), dtype=torch.float32)
        qvel = torch.zeros((2, backend.model.nv), dtype=torch.float32)
        ctrl = torch.zeros((2, backend.model.nu), dtype=torch.float32)
        target = torch.tensor([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]], dtype=torch.float32)
        q_index = backend.profile._bend_coordinates[0][0][0]
        qpos[0, q_index] += 0.1
        mask = torch.tensor([True, False])

        state = backend.set_world_states(mask, qpos, qvel, ctrl, target)
        torch.testing.assert_close(state["qpos"][0], qpos[0])
        torch.testing.assert_close(state["qpos"][1], before_qpos[1])
        torch.testing.assert_close(state["time"][0], torch.tensor(0.0))
        torch.testing.assert_close(state["time"][1], before_time[1])
        torch.testing.assert_close(state["target_xyz"][0], target[0])
        torch.testing.assert_close(state["target_xyz"][1], torch.zeros(3))
        self.assertEqual(tuple(state["sensordata"].shape), (2, 6))
        self.assertEqual(tuple(state["module_bend_angles"].shape), (2, 4, 2))
        self.assertEqual(tuple(state["module_bend_magnitude"].shape), (2, 4))
        self.assertAlmostEqual(float(state["module_bend_angles"][0, 0, 0]), 0.1, places=6)
        self.assertTrue(bool(torch.isfinite(state["sensordata"]).all()))
        floor_contacts = backend.floor_contact_mask(backend.model.geom("floor").id)
        self.assertEqual(tuple(floor_contacts.shape), (2,))
        self.assertEqual(floor_contacts.dtype, torch.bool)

    def test_heterogeneous_segment_force_kernel_matches_cpu_with_boundary_imu(self):
        import torch

        import mujoco
        from robots.conti.warp_backend_contract import create_modular_backends

        with tempfile.TemporaryDirectory() as directory:
            path = _write_five_module_profile(Path(directory))
            cpu, backend = create_modular_backends(
                path, worlds=1, warp_device="cpu",
                policy_period_s=0.0001, imu_boundary=4)
        qpos = np.asarray(backend.model.qpos0, dtype=np.float64).copy()
        for module, slides in enumerate(backend.profile._slide_coordinates):
            for qpos_index, _dof in slides:
                qpos[qpos_index] += 0.004
        for module, bends in enumerate(backend.profile._bend_coordinates):
            for qpos_index, _dof, axis in bends:
                qpos[qpos_index] += (0.03 + 0.005 * module) if axis == "y" else 0.0

        cpu_data = cpu.data[0]
        cpu_data.qpos[:] = qpos
        cpu_data.qvel[:] = 0.0
        cpu_data.ctrl[:] = 0.0
        cpu_data.time = 0.0
        cpu_data.qacc_warmstart[:] = 0.0
        cpu.api.apply_profile_forces(backend.model, cpu_data, backend.profile)
        mujoco.mj_forward(backend.model, cpu_data)

        mask = torch.ones(1, dtype=torch.bool)
        torch_qpos = torch.as_tensor(qpos[None, :], dtype=torch.float32)
        torch_qvel = torch.zeros((1, backend.model.nv), dtype=torch.float32)
        torch_ctrl = torch.zeros((1, backend.model.nu), dtype=torch.float32)
        state = backend.set_world_states(mask, torch_qpos, torch_qvel, torch_ctrl)
        np.testing.assert_allclose(
            state["qfrc_applied"].cpu().numpy()[0], cpu_data.qfrc_applied,
            rtol=2e-5, atol=1e-4)
        self.assertGreater(float(np.max(np.abs(cpu_data.qfrc_applied))), 0.0)
        self.assertEqual(tuple(state["sensordata"].shape), (1, 12))
        self.assertTrue(bool(torch.isfinite(state["sensordata"]).all()))


if __name__ == "__main__":
    unittest.main()
