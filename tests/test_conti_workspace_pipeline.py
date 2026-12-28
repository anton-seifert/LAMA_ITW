"""V3.5 raw-plan and cache contracts."""

import os
from pathlib import Path
import unittest
import numpy as np

from robots.conti import workspace_pipeline


class WorkspacePipelineTests(unittest.TestCase):
    def test_raw_plan_contains_exact_seven_model_bounded_traces(self):
        jobs = workspace_pipeline.raw_plan(.2)
        self.assertEqual(tuple(job[0] for job in jobs), workspace_pipeline.RAW_NAMES)
        self.assertEqual(len(jobs), 7)
        for name, commands, parameters in jobs:
            with self.subTest(name=name):
                self.assertEqual(commands.ndim, 2)
                self.assertEqual(commands.shape[1], 4)
                self.assertTrue(np.isfinite(commands).all())
                self.assertGreaterEqual(float(commands.min()), -1e-8)
                self.assertLessEqual(float(commands.max()), .2 + 1e-8)
                self.assertIn("family", parameters)
        for name in workspace_pipeline.RAW_NAMES[-3:]:
            job = next(item for item in jobs if item[0] == name)
            self.assertEqual(job[2]["seed"], int(name.removeprefix("burst_seed")))
            self.assertEqual(job[2]["control_budget"], 2000)

    def test_worker_count_and_memory_guard_are_explicit(self):
        self.assertEqual(workspace_pipeline.MEMORY_FLOOR_BYTES, 1_500_000_000)
        self.assertEqual(workspace_pipeline.MEMORY_POLL_S, 60)

    @unittest.skipUnless(os.environ.get("CONTINUM_REFERENCE_ROOT"),
                         "set CONTINUM_REFERENCE_ROOT to compare local historical reference traces")
    def test_new_raw_samples_match_historical_v31_and_burst_reference_traces(self):
        root = Path(os.environ["CONTINUM_REFERENCE_ROOT"])
        cache_root = Path(os.environ.get(
            "CONTINUM_V35_RAW_ROOT",
            Path(__file__).resolve().parents[1] / "logs/conti/workspaces"))
        entries = workspace_pipeline._raw_entries(
            cache_root, "456995778793b2ac254986664c655a14a5bb05b7474c2634c2882a9ecf295fbe")
        self.assertIsNotNone(entries)
        v31 = root / "logs/conti/experiments/sweep-v3.1-20261227-174400"
        v34 = root / "logs/conti/experiments/sweep-v3.4-patterns-20261228"
        references = {
            "slow_shared": v31 / "slow_shared.npz",
            "slow_independent": v31 / "slow_independent.npz",
            "fast_shared": v31 / "fast_shared.npz",
            "fast_independent": v31 / "fast_independent.npz",
            **{f"burst_seed{seed}": v34 / f"burst_hold_random-seed{seed}.npz"
               for seed in workspace_pipeline.BURST_SEEDS},
        }
        for entry in entries:
            with self.subTest(trace=entry["name"]), np.load(entry["path"]) as actual, \
                    np.load(references[entry["name"]]) as expected:
                np.testing.assert_array_equal(actual["tcp"], expected["tcp"])
                np.testing.assert_array_equal(actual["ctrl"], expected["ctrl"])


if __name__ == "__main__":
    unittest.main()

