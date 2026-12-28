"""Focused tests for the reusable, split-free sweep workspace layers."""

import base64
import math
import unittest

import numpy as np

from robots.conti import workspace_hull


class WorkspaceHullTests(unittest.TestCase):
    def test_pchip_preserves_monotone_data_and_is_deterministic(self):
        x = np.array([0., 1., 2., 3.])
        y = np.array([0., 1., 1.5, 2.])
        slopes = workspace_hull.pchip_slopes(x, y)
        values = [workspace_hull.pchip_value(x, y, slopes, q) for q in np.linspace(0, 3, 31)]
        self.assertTrue(all(a <= b for a, b in zip(values, values[1:])))
        np.testing.assert_allclose(values, [
            workspace_hull.pchip_value(x, y, slopes, q) for q in np.linspace(0, 3, 31)
        ])

    def test_empty_angular_bins_remain_empty_and_endpoints_obey_length(self):
        lower = np.full(90, np.nan)
        upper = np.full(90, np.nan)
        counts = np.zeros(90, dtype=int)
        lower[[0, 1, 3, 4]] = [20, 40, 60, 80]
        upper[[0, 1, 3, 4]] = [50, 70, 90, 110]
        counts[[0, 1, 3, 4]] = 1
        fit = workspace_hull.fit_contours(lower, upper, counts, 120)
        self.assertTrue(math.isnan(fit["inner_mm"][2]))
        self.assertTrue(math.isnan(fit["outer_mm"][2]))
        self.assertEqual(fit["outer_mm"][0], 120)
        self.assertTrue(all((not math.isfinite(x)) or 0 <= x <= 120 for x in fit["outer_mm"]))

    def test_derived_layers_are_sorted_deduplicated_and_center_limited(self):
        points = np.array([
            [0.0, 0.0, 0.49],
            [0.05, 0.0, 0.48],
            [-0.05, 0.0, 0.48],
            [0.08, 0.0, 0.35],
            [0.0, 0.08, 0.35],
            [0.0, -0.08, 0.35],
            [0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ])
        result = workspace_hull.derive([points], .01, .5, 500)
        self.assertEqual(result["measured_cells"], sorted(set(map(tuple, result["measured_cells"]))))
        self.assertEqual(result["hull_cells"], sorted(set(map(tuple, result["hull_cells"]))))
        self.assertEqual(result["workspace_cells"], sorted(set(map(tuple, result["workspace_cells"]))))
        for layer in ("rotated_cells", "hull_cells", "workspace_cells"):
            for cell in result[layer]:
                self.assertLessEqual(
                    math.sqrt(sum(((axis + .5) * .01) ** 2 for axis in cell)), .5 + 1e-12
                )
        self.assertTrue(any(cell[0] < 0 for cell in result["signed_xz_cells"]))
        self.assertTrue(any(cell[0] > 0 for cell in result["signed_xz_cells"]))
        self.assertGreater(len(result["signed_xz_cells"]), 0)

    def test_hull_defaults_are_the_documented_replay_settings(self):
        self.assertEqual(workspace_hull.DEFAULTS, {
            "inner_algorithm": "spline", "outer_algorithm": "adaptive",
            "support_count": 4, "smoothing": 0.0, "adaptive_tolerance_mm": 0.0,
            "curve_pad_mm": 9.0, "fix_top": True, "fix_bottom": True,
        })


if __name__ == "__main__":
    unittest.main()

