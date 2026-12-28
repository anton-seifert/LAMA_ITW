import base64
import json
from pathlib import Path
import unittest

import numpy as np

from robots.conti import sweep_v3_3_compare as compare


class ComparisonDataTests(unittest.TestCase):
    def test_packed_set_union_deduplicates_cells(self):
        left = {"bits": compare._b64_bits({1, 5, 9}, 32)}
        right = {"bits": compare._b64_bits({5, 10}, 32)}
        self.assertEqual(compare.union_count([left, right], "bits"), 4)

    def test_voxel_linear_ids_cover_full_grid_without_collisions(self):
        self.assertEqual(compare.voxel_linear_id(-50, -50, 0), 0)
        self.assertEqual(compare.voxel_linear_id(49, 49, 49), 499999)
        self.assertEqual(compare.top_linear_id(0), 0)
        self.assertEqual(compare.top_linear_id(4950), 99)
        self.assertEqual(compare.top_linear_id(495000), 9900)
        self.assertEqual(compare.top_linear_id(499999), 9999)
        ids = {
            compare.voxel_linear_id(-50, -50, 0),
            compare.voxel_linear_id(-50, 49, 0),
            compare.voxel_linear_id(49, -50, 0),
            compare.voxel_linear_id(49, 49, 49),
        }
        self.assertEqual(len(ids), 4)

    def test_folded_rz_uses_horizontal_radius_and_keeps_sign_projection_separate(self):
        points = np.array([[.030, .040, .430], [-.030, -.040, .430]])
        self.assertEqual(compare._folded_rz_cells(points), {5 * 50 + 43})
        raw_xz = {tuple(cell) for cell in compare.sweep_v3_1._xz_cells(
            points, .01, upper_only=True)}
        self.assertEqual(raw_xz, {(-3, 43), (3, 43)})

    def test_local_card_reproduces_historical_rotation_totals(self):
        run = Path("logs/conti/experiments/sweep-v3.3-intervals-20261228")
        report = run / "vergleich-analyse.json"
        if not report.is_file():
            self.skipTest("Local sweep data and generated comparison card are not present.")
        data = json.loads(report.read_text())
        self.assertEqual(data["reproduction_checks"]["v31_slow_fast_rotated"], 104544)
        self.assertEqual(data["reproduction_checks"]["v31_all_rotated"], 105320)
        self.assertFalse(any(row["id"].startswith("v1_") for row in data["series"]))

    def test_local_card_top_view_matches_rotated_voxel_bits(self):
        card = Path("logs/conti/experiments/sweep-v3.3-intervals-20261228/gesamtvergleich.html")
        if not card.is_file():
            self.skipTest("Local sweep data and generated comparison card are not present.")
        html = card.read_text()
        start = html.index("const DATA = ") + len("const DATA = ")
        end = html.index(";\nconst N=", start)
        rows = json.loads(html[start:end])["series"]
        for row in rows:
            volume = np.unpackbits(np.frombuffer(base64.b64decode(row["ring"]), dtype=np.uint8),
                                   bitorder="little")[:500000]
            expected = np.zeros(10000, dtype=np.uint8)
            for voxel in np.flatnonzero(volume):
                expected[(voxel // 5000) * 100 + ((voxel // 50) % 100)] = 1
            top = np.unpackbits(np.frombuffer(base64.b64decode(row["top"]), dtype=np.uint8),
                                bitorder="little")[:10000]
            self.assertTrue(np.array_equal(top, expected), row["id"])


if __name__ == "__main__":
    unittest.main()
