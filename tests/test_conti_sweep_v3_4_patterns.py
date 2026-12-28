import unittest

import numpy as np

from robots.conti import sweep_v3_4_patterns as patterns


class V34PatternTests(unittest.TestCase):
    def test_exactly_eighteen_distinct_patterns_and_three_seed_jobs(self):
        jobs, unique = patterns.make_plan()
        self.assertEqual(len(patterns.PATTERNS), 18)
        self.assertEqual(len(jobs), 54)
        self.assertEqual(unique, {"20261231": 18, "20261232": 18, "20261233": 18})
        self.assertEqual(len({job["command_sha256"] for job in jobs}), 54)
        for job in jobs:
            self.assertEqual(job["commands"].shape, (2000, 4))
            self.assertTrue(np.isfinite(job["commands"]).all())
            self.assertGreaterEqual(float(job["commands"].min()), 0)
            self.assertLessEqual(float(job["commands"].max()), .2 + 1e-7)

    def test_seeded_pattern_is_reproducible_but_seed_changes_trace(self):
        first, _ = patterns.commands_for("phase_jittered_multisine", 20261231)
        repeat, _ = patterns.commands_for("phase_jittered_multisine", 20261231)
        other_seed, _ = patterns.commands_for("phase_jittered_multisine", 20261232)
        self.assertTrue(np.array_equal(first, repeat))
        self.assertFalse(np.array_equal(first, other_seed))

    def test_speed_fade_has_seed_specific_phase(self):
        first, _ = patterns.commands_for("speed_fade_triangle", 20261231)
        second, _ = patterns.commands_for("speed_fade_triangle", 20261232)
        self.assertFalse(np.array_equal(first, second))

    def test_ramps_are_bounded_between_control_steps(self):
        for name in patterns.PATTERNS:
            commands, _ = patterns.commands_for(name, 20261231)
            self.assertLessEqual(float(np.abs(np.diff(commands, axis=0)).max()), .040001, name)


if __name__ == "__main__":
    unittest.main()
