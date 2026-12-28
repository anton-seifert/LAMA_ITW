import unittest

import numpy as np

from robots.conti import sweep_v3_1 as sweep


class SweepV31Test(unittest.TestCase):
    def test_preloads_include_zero_dense_low_and_full_scale(self):
        self.assertEqual(sweep.PRELOADS[0], 0.0)
        self.assertEqual(sweep.PRELOADS[-1], 1.0)
        self.assertGreaterEqual(sum(value <= .02 for value in sweep.PRELOADS), 7)

    def test_pair_formula_and_signed_endpoints(self):
        for difference, expected in ((-.5, (.2, .7)), (.5, (.7, .2)), (-1, (0, 1)), (1, (1, 0))):
            m1, m3 = sweep.pair_commands(.7, .4, difference)
            self.assertTrue(np.allclose((m1, m3), expected))
            if abs(difference) < 1:
                self.assertAlmostEqual(min(m1, m3), .4 * (1 - abs(difference)))
        with self.assertRaises(ValueError):
            sweep.pair_commands(.7, .4, 1.01)

    def test_triangles_keep_passive_pair_equal_and_span_both_directions(self):
        for speed in ("slow", "fast"):
            shared = sweep.triangle_commands(.2, speed=speed, coupling="shared", levels=(0, .1, 1))
            independent = sweep.triangle_commands(.2, speed=speed, coupling="independent", levels=(0, .1, 1))
            self.assertTrue(np.allclose(shared[:, 1], shared[:, 3]))
            self.assertGreaterEqual(float(shared.min()), 0)
            self.assertLessEqual(float(shared.max()), .200001)
            self.assertAlmostEqual(float(np.max(shared[:, 0] - shared[:, 2])), .2)
            self.assertAlmostEqual(float(np.min(shared[:, 0] - shared[:, 2])), -.2)
            self.assertFalse(np.array_equal(shared, independent))

    def test_random_commands_repeat_with_seed_and_use_variable_ramps(self):
        first, ramps_a, triples_a = sweep.random_commands(.2, seed=37, targets=20)
        second, ramps_b, triples_b = sweep.random_commands(.2, seed=37, targets=20)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(ramps_a, ramps_b)
        self.assertEqual(triples_a, triples_b)
        self.assertGreater(len(set(ramps_a)), 1)
        self.assertTrue(np.all(first >= 0))
        self.assertTrue(np.all(first <= .2))
        self.assertTrue(np.allclose(first[:, 1], first[:, 3]))

    def test_folded_xz_cells_include_negative_side(self):
        points = np.array([[-.011, 0, .421], [.011, 0, .421]])
        positive = sweep._xz_cells(points, .01, fold=True, side="positive")
        negative = sweep._xz_cells(points, .01, fold=True, side="negative")
        folded = sweep._xz_cells(points, .01, fold=True)
        self.assertEqual(positive, negative)
        self.assertEqual(folded, positive)

    def test_gap_diagnostic_only_marks_bracketed_single_cell_holes(self):
        self.assertEqual(sweep._gap_diagnostic({(2, 4), (4, 4), (7, 4)}), {(3, 4)})

    def test_rotation_uses_only_observed_radial_height_pairs(self):
        cells = sweep._rotate_profile({(0, 0)}, .01, .04)
        self.assertTrue(cells)
        for x, y, z in cells:
            self.assertEqual(z, 0)
            center_r = np.hypot((x + .5) * .01, (y + .5) * .01)
            self.assertEqual(int(center_r // .01), 0)

    def test_polar_envelope_does_not_fill_empty_bins(self):
        radius, edge = .3, .01
        counts = np.zeros(90, dtype=np.int64)
        lower = np.full(90, np.inf)
        upper = np.full(90, -np.inf)
        counts[3], lower[3], upper[3] = 1, .10, .20
        base, padded, contour = sweep._polar_envelope(lower, upper, counts, edge, radius)
        self.assertTrue(padded)
        self.assertEqual({row["angle_deg"] for row in contour}, {3.5})
        n = int(np.ceil(radius / edge))
        for x, y, z, _ in padded:
            rxy = np.hypot((x + .5) * edge, (y + .5) * edge)
            height = (z + .5) * edge
            angle = int(np.degrees(np.arctan2(rxy, height)))
            self.assertGreater(counts[angle], 0)
        base_xz, padded_xz = sweep._polar_xz_envelope(lower, upper, counts, edge, radius,
                                                     folded=True)
        self.assertTrue(padded_xz)
        for x, z, _ in padded_xz:
            angle = int(np.degrees(np.arctan2((x + .5) * edge, (z + .5) * edge)))
            self.assertGreater(counts[angle], 0)


if __name__ == "__main__":
    unittest.main()
