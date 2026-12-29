import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from robots.conti.warp_trajectory import (
    PROFILE_NAMES,
    REFERENCE_PARAMETERS,
    _axial_qpos_metadata,
    _common_axial_start_qpos,
    _c2_gate_summary,
    _comparison,
    _control_series,
    _offset_mujoco_start,
    _offset_warp_start,
    RESET_TOLERANCES,
    TRAJECTORY_TOLERANCES,
    run_c2_diagnosis,
)


class _FakeWarpArray:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32).copy()

    def numpy(self):
        return self.value.copy()

    def assign(self, value):
        self.value = np.asarray(value, dtype=np.float32).copy()


class _FakeWarpData:
    def __init__(self, value):
        self.qpos = _FakeWarpArray(value)


class _FakeWarp:
    @staticmethod
    def synchronize_device(_device):
        pass


class _FakeMjWarp:
    @staticmethod
    def forward(_model, _data):
        pass


class TestTrajectoryProfiles(unittest.TestCase):
    @staticmethod
    def _c2_gate_fixture(*, fail_other_reset_sensor=False, fail_post_reset_sensor=False):
        channels = [
            {"index": i, "channel": f"accel.{axis}", "unit": "m/s^2"}
            for i, axis in enumerate(("x", "y", "z"))
        ] + [
            {"index": i + 3, "channel": f"gyro.{axis}", "unit": "rad/s"}
            for i, axis in enumerate(("x", "y", "z"))
        ]
        rows = [{
            "index": channel["index"], "channel": channel["channel"],
            "unit": channel["unit"], "max_abs": 4e-6 if channel["channel"] == "accel.z" else 0.0,
            "within_tolerance": not (fail_other_reset_sensor and channel["channel"] == "gyro.x"),
        } for channel in channels]
        passed = {"within_tolerance": True}
        return {
            "status": "tolerance_failed",
            "sensor_channels": channels,
            "trajectory_check": {"metrics": {
                "qpos": {"within_tolerance": True},
                "qvel": {"within_tolerance": True},
                "sensordata": {"within_tolerance": False},
            }},
            "post_reset_sensor_check": {"metrics": {"sensordata": {
                "within_tolerance": not fail_post_reset_sensor}}},
            "reset_restore": {
                "mujoco": passed,
                "warp": passed,
                "same_start_across_worlds": passed,
                "cross_backend": {"metrics": {
                    "qpos": {"within_tolerance": True},
                    "sensordata": {"within_tolerance": False},
                }},
                "sensor_channels_cross_backend": rows,
            },
            "reset_replay": {
                "mujoco_repeat": passed, "warp_repeat": passed, "cross_backend": passed,
            },
        }

    def test_six_profiles_share_bounded_four_motor_controls(self):
        controls = _control_series(3000, 0.0001, 0.3)
        self.assertEqual(controls.shape, (3000, 6, 4))
        self.assertEqual(PROFILE_NAMES, ("rest", "single_pull", "compression", "step", "unload", "mix4"))
        self.assertTrue(np.all(controls >= 0.0))
        self.assertTrue(np.all(controls <= 0.01))
        np.testing.assert_array_equal(controls[:, 0], np.zeros((3000, 4)))
        np.testing.assert_allclose(controls[:, 1, 0], 0.005)
        np.testing.assert_allclose(controls[:, 2], 0.01)
        self.assertEqual(controls[999, 3, 0], 0.0)
        self.assertEqual(controls[1000, 3, 0], 0.01)
        self.assertEqual(controls[1499, 4, 0], 0.01)
        self.assertEqual(controls[1500, 4, 0], 0.0)
        self.assertGreater(float(np.ptp(controls[:, 5])), 0.005)

    def test_axial_offset_uses_one_shared_float32_start_for_all_slides(self):
        import mujoco
        from robots.conti.warp_check import build_arm_xml

        model = mujoco.MjModel.from_xml_string(build_arm_xml(parameters=REFERENCE_PARAMETERS))
        slides = _axial_qpos_metadata(mujoco, model)
        self.assertEqual(len(slides), 15)
        worlds = 6
        mujoco_data = [mujoco.MjData(model) for _ in range(worlds)]
        warp_data = _FakeWarpData(np.tile(model.qpos0.astype(np.float32), (worlds, 1)))
        offset = 1e-6

        _offset_mujoco_start(mujoco, model, mujoco_data, slides, offset)
        _offset_warp_start(_FakeMjWarp, _FakeWarp, None, warp_data,
                           worlds, slides, offset, "cpu")

        indices = [slide["qpos_index"] for slide in slides]
        mujoco_values = np.stack([item.qpos[indices] for item in mujoco_data])
        warp_values = warp_data.qpos.numpy()[:, indices]
        self.assertTrue(np.array_equal(mujoco_values, warp_values.astype(np.float64)))
        for index, slide in enumerate(slides):
            expected = _common_axial_start_qpos(slide, offset)
            self.assertTrue(np.all(mujoco_values[:, index] == expected))
            self.assertTrue(np.all(warp_values[:, index] == np.float32(expected)))
            self.assertGreaterEqual(expected, slide["lower_qpos"])
            self.assertLessEqual(expected, slide["upper_qpos"])

    def test_axial_offset_outside_joint_range_fails(self):
        import mujoco
        from robots.conti.warp_check import build_arm_xml

        model = mujoco.MjModel.from_xml_string(build_arm_xml(parameters=REFERENCE_PARAMETERS))
        slides = _axial_qpos_metadata(mujoco, model)
        data = [mujoco.MjData(model)]
        offset = slides[0]["initial_qpos"] - slides[0]["lower_qpos"] + 1e-6
        with self.assertRaisesRegex(ValueError, "outside"):
            _offset_mujoco_start(mujoco, model, data, slides, offset)
        warp_data = _FakeWarpData(np.tile(model.qpos0.astype(np.float32), (1, 1)))
        with self.assertRaisesRegex(ValueError, "outside"):
            _offset_warp_start(_FakeMjWarp, _FakeWarp, None, warp_data,
                               1, slides, offset, "cpu")

    def test_zero_axial_offset_keeps_original_reference(self):
        import mujoco
        from robots.conti.warp_check import build_arm_xml

        model = mujoco.MjModel.from_xml_string(build_arm_xml(parameters=REFERENCE_PARAMETERS))
        slides = _axial_qpos_metadata(mujoco, model)
        mujoco_data = [mujoco.MjData(model)]
        original_qpos = mujoco_data[0].qpos.copy()
        warp_original = np.tile(model.qpos0.astype(np.float32), (1, 1))
        warp_data = _FakeWarpData(warp_original)

        _offset_mujoco_start(mujoco, model, mujoco_data, slides, 0.0)
        _offset_warp_start(_FakeMjWarp, _FakeWarp, None, warp_data,
                           1, slides, 0.0, "cpu")

        np.testing.assert_array_equal(mujoco_data[0].qpos, original_qpos)
        np.testing.assert_array_equal(warp_data.qpos.numpy(), warp_original)
        self.assertEqual(_common_axial_start_qpos(slides[0], 0.0), slides[0]["initial_qpos"])

    def test_tolerance_report_names_case_time_and_units(self):
        reference = {"tcp_site_xpos_m": np.zeros((3, 6, 3))}
        candidate = {"tcp_site_xpos_m": np.zeros((3, 6, 3))}
        candidate["tcp_site_xpos_m"][2, 3, 1] = 2e-5
        report = _comparison(reference, candidate, {"tcp_site_xpos_m": 1e-5},
                             sample_steps=[0, 10, 20], timestep_s=0.0001)
        metric = report["metrics"]["tcp_site_xpos_m"]
        self.assertFalse(metric["within_tolerance"])
        self.assertEqual(metric["case"], "step")
        self.assertEqual(metric["sample_step"], 20)
        self.assertAlmostEqual(metric["time_s"], 0.002)
        self.assertEqual(metric["unit"], "m")

    def test_c2_diagnostic_keeps_fixed_gate_and_source_identity(self):
        raw = self._c2_gate_fixture(fail_post_reset_sensor=True)
        with patch("robots.conti.warp_trajectory.run_trajectory_check", return_value=raw) as run:
            report = run_c2_diagnosis()
        self.assertEqual(run.call_args.kwargs["axial_start_offset_m"], 1e-6)
        self.assertEqual(report["strict_gate_status"], "tolerance_failed")
        self.assertEqual(report["status"], "tolerance_failed")
        self.assertFalse(report["strict_gate_passed"])
        self.assertFalse(report["limits_changed"])
        self.assertEqual(report["fixed_tolerances_max_abs"]["trajectory"], TRAJECTORY_TOLERANCES)
        self.assertEqual(report["fixed_tolerances_max_abs"]["reset"], RESET_TOLERANCES)
        self.assertEqual(len(report["source_identity_sha256"]), 4)
        self.assertEqual(report["raw_comparison_status"], "tolerance_failed")
        self.assertEqual(report["gate"]["diagnostic_only_reset_channel"]["channel"], "accel.z")
        self.assertTrue(report["gate"]["diagnostic_only_reset_channel"]["excluded_from_acceptance_gate"])

    def test_c2_gate_exempts_only_reset_time_accel_z(self):
        from robots.conti.warp_trajectory import _c2_gate_summary

        fixture = self._c2_gate_fixture()
        fixture["trajectory_check"]["metrics"]["sensordata"]["within_tolerance"] = True
        gate = _c2_gate_summary(fixture)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["diagnostic_only_reset_channel"]["max_abs"], 4e-6)

        other_sensor_failure = self._c2_gate_fixture(fail_other_reset_sensor=True)
        other_sensor_failure["trajectory_check"]["metrics"]["sensordata"]["within_tolerance"] = True
        self.assertFalse(_c2_gate_summary(other_sensor_failure)["reset_checks"][
            "cross_backend_sensor_channels_except_accel_z"])
        self.assertFalse(_c2_gate_summary(self._c2_gate_fixture(
            fail_post_reset_sensor=True))["trajectory_checks"]["post_reset_sensordata"])


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "optional MuJoCo Warp extra is not installed")
class TestWarpTrajectoryCPU(unittest.TestCase):
    def test_six_world_trajectory_and_reset_replay(self):
        from pathlib import Path
        from robots.conti.warp_trajectory import run_trajectory_check

        report = run_trajectory_check(
            device="cpu",
            duration_s=0.3,
            sample_every_steps=300,
            parameters=REFERENCE_PARAMETERS,
            step_us=1000.0,
            cache_dir=Path("/tmp/conti-warp-test-cache"),
        )
        self.assertIn(report["status"], {"passed", "tolerance_failed"})
        self.assertEqual(report["protocol"]["worlds_in_parallel"], 6)
        self.assertEqual(report["protocol"]["physics_steps"], 300)
        self.assertTrue(all(metric["finite"] for metric in
                            report["trajectory_check"]["metrics"].values()))
        self.assertTrue(report["reset_restore"]["same_start_across_worlds"]["within_tolerance"])
        self.assertEqual(report["reset_replay"]["steps_from_reset"], 100)


if __name__ == "__main__":
    unittest.main()
