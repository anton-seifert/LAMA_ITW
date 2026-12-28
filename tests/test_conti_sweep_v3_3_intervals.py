import unittest

import numpy as np

from robots.conti import sweep_v3_3_intervals as intervals


class IntervalSweepTests(unittest.TestCase):
    def test_window_schedule_overlaps_and_returns(self):
        windows = intervals.interval_windows()
        self.assertEqual(windows[0], (0.0, 0.05, 1))
        self.assertTrue(np.allclose(windows[6], (.15, .2, 1)))
        self.assertTrue(np.allclose(windows[-1], (0.0, .05, -1)))
        self.assertTrue(all(windows[i][0] <= windows[i - 1][1] for i in range(1, 7)))
        self.assertTrue(all(windows[i][1] >= windows[i + 1][0]
                            for i in range(6, len(windows) - 1)))


    def test_ramps_are_deterministic_bounded_and_keep_passive_pair(self):
        first, _ = intervals.interval_commands(.2, 20261228, "m3", 2000)
        repeated, _ = intervals.interval_commands(.2, 20261228, "m3", 2000)
        mirrored, _ = intervals.interval_commands(.2, 20261228, "m1", 2000)
        self.assertEqual(first.shape, (2000, 4))
        self.assertTrue(np.array_equal(first, repeated))
        self.assertTrue(np.allclose(first[:, [1, 3]], .005))
        self.assertTrue(np.allclose(first[:, 0], .020))
        self.assertTrue(np.allclose(mirrored[:, [1, 3]], .005))
        self.assertTrue(np.allclose(mirrored[:, 2], .020))
        self.assertEqual(first[:, 2].min(), 0)
        self.assertGreater(first[:, 2].max(), .15)
        self.assertEqual(first[-1, 2], 0)
        self.assertLessEqual(np.max(np.abs(np.diff(first, axis=0))), .0200001)
        self.assertTrue(np.isfinite(first).all())


if __name__ == "__main__":
    unittest.main()
