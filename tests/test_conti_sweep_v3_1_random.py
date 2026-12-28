import unittest

import numpy as np

from robots.conti import sweep_v3_1 as sweep
from robots.conti import sweep_v3_1_random as random_sweep


class SweepV31RandomTest(unittest.TestCase):
    def test_baseline_is_exact_old_random_prefix(self):
        expected, _, _ = sweep.random_commands(.2, seed=41, targets=96)
        actual = random_sweep.baseline_commands(.2, 41, budget=2000)
        self.assertTrue(np.array_equal(actual, expected[:2000]))

    def test_single_motor_methods_keep_passive_and_counter_fixed(self):
        for side, counter_idx, active_idx in (("m1", 2, 0), ("m3", 0, 2)):
            commands, _ = random_sweep.single_motor_commands(.2, 83, side, budget=2000)
            self.assertEqual(commands.shape, (2000, 4))
            self.assertTrue(np.allclose(commands[:, 1], .005, atol=1e-7))
            self.assertTrue(np.allclose(commands[:, 3], .005, atol=1e-7))
            self.assertTrue(np.allclose(commands[:, counter_idx], .02, atol=1e-7))
            self.assertGreater(len(np.unique(commands[:, active_idx])), 15)

    def test_single_motor_pair_conversion_preserves_v31_formula(self):
        for m1, m3 in ((0, .02), (.01, .02), (.02, .02), (.06, .02), (.02, 0), (.02, .06)):
            common, difference = random_sweep._pair_for_fixed_counter(m1, m3, .2)
            actual = sweep.pair_commands(0, common, difference)
            self.assertTrue(np.allclose(actual, (m1 / .2, m3 / .2), atol=1e-12))

    def test_low_preload_fine_method_uses_v31_formula_and_many_combinations(self):
        commands, metadata = random_sweep.fine_low_commands(.2, 119, budget=2000)
        self.assertEqual(commands.shape, (2000, 4))
        self.assertTrue(np.allclose(commands[:, 1], commands[:, 3]))
        self.assertGreaterEqual(float(commands[:, 1].min()), 0)
        self.assertLessEqual(float(commands[:, 1].max()), .010001)
        self.assertGreater(len(np.unique(commands, axis=0)), 250)
        self.assertEqual(metadata["difference_fraction"], [-.1, .1])

    def test_fast_independent_seed_is_reproducible_and_alternates_signs(self):
        first, _ = random_sweep.fast_independent_commands(.2, 271, budget=2000)
        second, _ = random_sweep.fast_independent_commands(.2, 271, budget=2000)
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.allclose(first[:, 1], first[:, 3]))
        self.assertGreater(len(np.unique(first, axis=0)), 500)

    def test_every_paired_job_has_equal_budget(self):
        plan = random_sweep.make_plan(.2, seeds=(4, 5, 6), budget=2000)
        self.assertEqual(len(plan), 15)
        self.assertEqual({name for name, _, _, _ in plan}, set(random_sweep.VARIANTS))
        self.assertEqual({seed for _, seed, _, _ in plan}, {4, 5, 6})
        self.assertTrue(all(len(commands) == 2000 for _, _, commands, _ in plan))

    def test_gap_diagnostic_and_outer_region_metrics(self):
        points = np.array([[.025, 0, .425], [.355, 0, .345], [-.074, 0, .494]])
        commands = np.zeros((2, 4))
        hit_steps, best = random_sweep._gap_hit_details(points, commands, stride=100)
        self.assertEqual(hit_steps, [0])
        self.assertIsNotNone(best)
        metrics = random_sweep._record_metrics(points, commands, .5, set(), stride=100)
        self.assertEqual(metrics["upper_gap_observed"], 2)
        self.assertEqual(metrics["outer_r350_cells"], 1)


if __name__ == "__main__":
    unittest.main()
