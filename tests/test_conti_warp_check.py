import importlib.util
from pathlib import Path
from unittest.mock import patch
import unittest

from robots.conti.warp_check import build_arm_xml


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PARAMETERS = ROOT / "robots/conti/arm_reference.json"


class TestWarpArmPreparation(unittest.TestCase):
    def test_arm_reference_is_a_partial_override_on_trial_model(self):
        xml = build_arm_xml(parameters=REFERENCE_PARAMETERS)
        self.assertIn('ctrlrange="0 0.01"', xml)
        self.assertIn("0.8307888029396937", xml)


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "optional MuJoCo Warp extra is not installed")
class TestWarpArmCPUCompatibility(unittest.TestCase):
    def test_generated_arm_conversion_and_one_step(self):
        from robots.conti.warp_check import check_xml

        report = check_xml(
            build_arm_xml(parameters=REFERENCE_PARAMETERS),
            device="cpu",
            cache_dir=Path("/tmp/conti-warp-test-cache"),
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["integrator_preserved"], "mjINT_IMPLICITFAST")
        self.assertEqual(report["warp_integrator"], "IMPLICITFAST")
        self.assertEqual(report["model"]["dimensions"]["ntendon"], 19)
        self.assertEqual(report["observed"]["sensor_shape"], [1, 6])
        self.assertEqual(report["observed"]["tendon_length_shape"], [1, 19])

    def test_optional_boundary_imu_is_preserved(self):
        from robots.conti.warp_check import check_xml

        report = check_xml(
            build_arm_xml(parameters=REFERENCE_PARAMETERS, imu_boundary=3),
            device="cpu",
            cache_dir=Path("/tmp/conti-warp-test-cache"),
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["model"]["dimensions"]["nsensor"], 4)
        self.assertEqual(report["observed"]["sensor_shape"], [1, 12])

    def test_100_substeps_match_cpu_reference_and_tcp(self):
        from robots.conti.warp_benchmark import run_benchmark

        report = run_benchmark(
            device="cpu",
            batch_sizes=[1, 8],
            steps=100,
            warmup_steps=16,
            repeats=1,
            parameters=REFERENCE_PARAMETERS,
            cache_dir=Path("/tmp/conti-warp-test-cache"),
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["protocol"]["timed_steps_per_repeat"], 100)
        self.assertIn("tcp_site_xpos", report["protocol"]["tolerances_max_abs"])
        self.assertTrue(all(result["within_tolerance"] for result in report["state_checks"]))

    def test_large_batch_failure_keeps_completed_results(self):
        import json
        import robots.conti.warp_benchmark as benchmark

        original = benchmark._warp_run

        def fail_on_eight(mjw, wp, warp_model, model, device, worlds,
                          control, warmup_steps, steps, repeats, tcp_site_id):
            if worlds == 8:
                raise MemoryError("simulated batch allocation failure")
            return original(mjw, wp, warp_model, model, device, worlds,
                            control, warmup_steps, steps, repeats, tcp_site_id)

        with patch.object(benchmark, "_warp_run", side_effect=fail_on_eight):
            report = benchmark.run_benchmark(
                device="cpu",
                batch_sizes=[1, 8],
                steps=1,
                warmup_steps=0,
                repeats=1,
                parameters=REFERENCE_PARAMETERS,
                cache_dir=Path("/tmp/conti-warp-test-cache"),
            )
        self.assertEqual(report["status"], "partial")
        self.assertEqual([case["worlds"] for case in report["warp_cases"]], [1])
        self.assertEqual(report["batch_errors"][0]["worlds"], 8)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
