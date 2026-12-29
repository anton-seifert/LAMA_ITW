"""CPU backend contract tests for the optional four-module trial profile."""

from __future__ import annotations

import os
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from robots.conti.warp_backend_contract import (
    DEFAULT_PROFILE_SOURCE,
    MujocoCpuBackend,
    WarpBatchBackend,
    load_four_module_model,
    policy_substeps,
)


PROFILE_SOURCE = Path(os.environ.get(
    "CONTINUUM_MECHANICS_PROFILE_SOURCE", str(DEFAULT_PROFILE_SOURCE)))
HAS_WARP = (importlib.util.find_spec("mujoco_warp") is not None
            and importlib.util.find_spec("warp") is not None)


@unittest.skipUnless(PROFILE_SOURCE.is_file() and HAS_WARP,
                     "optional four-module MuJoCo-Warp dependencies are unavailable")
class FourModuleBackendContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api, cls.model, cls.profile, cls.identity = load_four_module_model(PROFILE_SOURCE)

    def test_cpu_and_warp_share_xml_forces_state_and_selective_reset(self):
        import mujoco

        class CountingProfileApi:
            def __init__(self, module):
                self.module = module
                self.force_calls = 0

            def __getattr__(self, name):
                return getattr(self.module, name)

            def apply_profile_forces(self, model, data, profile):
                self.force_calls += 1
                return self.module.apply_profile_forces(model, data, profile)

        counting_api = CountingProfileApi(self.api)
        cpu = MujocoCpuBackend(
            counting_api, self.model, self.profile, self.identity, worlds=2)
        warp = WarpBatchBackend(
            self.api, self.model, self.profile, self.identity,
            worlds=2, device="cpu")

        self.assertEqual(self.identity.profile_id, "four_module_glass_trial")
        self.assertEqual(self.identity.module_count, 4)
        self.assertEqual(cpu.identity.xml_sha256, warp.identity.xml_sha256)
        self.assertEqual(policy_substeps(self.model), 100)
        with self.assertRaisesRegex(ValueError, "fixed 10 ms"):
            policy_substeps(self.model, 0.02)
        self.assertEqual(cpu.substeps, warp.substeps)
        with self.assertRaisesRegex(ValueError, "CUDA Graph mode requires"):
            WarpBatchBackend(
                self.api, self.model, self.profile, self.identity,
                worlds=2, device="cpu", cuda_graph=True)

        # Give one world a known nonlinear axial/bending displacement and
        # verify both backends evaluate the existing profile force law.
        qpos = np.repeat(self.model.qpos0[None, :], 2, axis=0).astype(np.float64)
        for qpos_index, _dof in self.profile._slide_coordinates[0]:
            qpos[0, qpos_index] += 0.003
        for qpos_index, _dof, axis in self.profile._bend_coordinates[0]:
            if axis == "y":
                qpos[0, qpos_index] += 0.1
        cpu.data[0].qpos[:] = qpos[0]
        mujoco.mj_forward(self.model, cpu.data[0])
        warp_qpos = warp.data.qpos.numpy().copy()
        warp_qpos[0] = qpos[0].astype(np.float32)
        warp.data.qpos.assign(warp_qpos)
        warp.mjw.forward(warp.warp_model, warp.data)
        warp.wp.synchronize_device(warp.device)
        cpu_force = cpu.apply_forces()
        warp_force = warp.apply_forces()
        np.testing.assert_allclose(cpu_force, warp_force, rtol=1e-4, atol=1e-5)
        self.assertGreater(float(np.max(np.abs(cpu_force[0]))), 0.0)

        controls = np.zeros((2, self.model.nu), dtype=np.float32)
        controls[0, 0] = 0.005
        controls[1, 2] = 0.010
        initial_cpu = cpu.snapshot()
        cpu_calls_before = counting_api.force_calls
        warp_launches_before = warp.force_kernel_launch_count
        cpu_state = cpu.step_policy(controls)
        warp_state = warp.step_policy(controls)
        self.assertEqual(counting_api.force_calls - cpu_calls_before, 2 * 100 + 2)
        self.assertEqual(warp.force_kernel_launch_count - warp_launches_before, 100 + 1)
        self.assertEqual(warp.snapshot_force_refresh_count, 1)
        self.assertEqual(cpu.step_count, 100)
        self.assertEqual(warp.step_count, 100)

        # Independently replay the same 10 ms policy interval through MuJoCo
        # and explicitly refresh nonlinear forces and sensors at its endpoint.
        reference = [mujoco.MjData(self.model) for _ in range(2)]
        for world, data in enumerate(reference):
            data.qpos[:] = initial_cpu["qpos"][world]
            data.qvel[:] = initial_cpu["qvel"][world]
            data.time = float(initial_cpu["time"][world])
            data.ctrl[:] = controls[world]
            self.api.apply_profile_forces(self.model, data, self.profile)
            mujoco.mj_forward(self.model, data)
        for _ in range(100):
            for data in reference:
                self.api.apply_profile_forces(self.model, data, self.profile)
                mujoco.mj_step(self.model, data)
        for data in reference:
            self.api.apply_profile_forces(self.model, data, self.profile)
            mujoco.mj_forward(self.model, data)
        reference_state = {
            "qpos": np.stack([data.qpos for data in reference]),
            "qvel": np.stack([data.qvel for data in reference]),
            "ctrl": np.stack([data.ctrl for data in reference]),
            "sensordata": np.stack([data.sensordata for data in reference]),
            "time": np.asarray([data.time for data in reference]),
            "qfrc_applied": np.stack([data.qfrc_applied for data in reference]),
        }
        for field in reference_state:
            np.testing.assert_array_equal(cpu_state[field], reference_state[field])
        for state in (cpu_state, warp_state):
            self.assertEqual(state["qpos"].shape, (2, self.model.nq))
            self.assertEqual(state["qvel"].shape, (2, self.model.nv))
            self.assertEqual(state["ctrl"].shape, (2, self.model.nu))
            self.assertEqual(state["sensordata"].shape, (2, self.model.nsensordata))
            self.assertTrue(np.isfinite(state["qpos"]).all())
            self.assertTrue(np.isfinite(state["qvel"]).all())
            self.assertTrue(np.isfinite(state["sensordata"]).all())
            np.testing.assert_allclose(state["time"], [0.01, 0.01], rtol=0, atol=1e-7)
            np.testing.assert_array_equal(state["ctrl"], controls)

        cpu_before = cpu.snapshot()
        warp_before = warp.snapshot()
        zero = np.zeros(self.model.nu, dtype=np.float32)
        cpu.reset_world(0, zero)
        warp.reset_world(0, zero)
        cpu_after = cpu.snapshot()
        warp_after = warp.snapshot()
        np.testing.assert_allclose(cpu_after["qpos"][0], self.model.qpos0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(warp_after["qpos"][0], self.model.qpos0, rtol=0, atol=1e-7)
        self.assertFalse(np.any(cpu_after["qvel"][0]))
        self.assertFalse(np.any(warp_after["qvel"][0]))
        np.testing.assert_array_equal(cpu_after["ctrl"][0], zero)
        np.testing.assert_array_equal(warp_after["ctrl"][0], zero)
        np.testing.assert_allclose(cpu_after["time"][0], 0.0, atol=0, rtol=0)
        np.testing.assert_allclose(warp_after["time"][0], 0.0, atol=0, rtol=0)
        # Resetting world 0 must preserve every exposed field of world 1.
        for field in ("qpos", "qvel", "ctrl", "time"):
            np.testing.assert_array_equal(cpu_after[field][1], cpu_before[field][1])
            np.testing.assert_array_equal(warp_after[field][1], warp_before[field][1])
        np.testing.assert_array_equal(
            cpu_after["sensordata"][1], cpu_before["sensordata"][1])
        np.testing.assert_allclose(
            warp_after["sensordata"][1], warp_before["sensordata"][1],
            rtol=0, atol=1e-7)

    def test_invalid_controls_and_world_index_are_rejected(self):
        cpu = MujocoCpuBackend(self.api, self.model, self.profile, self.identity, worlds=2)
        with self.assertRaises(IndexError):
            cpu.reset_world(2)
        with self.assertRaisesRegex(ValueError, "actuator_ctrlrange"):
            cpu.step_policy(np.full((2, self.model.nu), 0.21, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "shape"):
            cpu.step_policy(np.zeros((self.model.nu,), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
