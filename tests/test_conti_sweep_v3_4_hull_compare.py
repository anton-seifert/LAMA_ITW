import unittest
from pathlib import Path

from robots.conti import sweep_v3_4_hull_compare as hulls


class V34HullCompareTests(unittest.TestCase):
    def test_reference_length_uses_unloaded_qpos_spring_not_reset(self):
        xml = Path("logs/conti/experiments/sweep-v3.1-20261227-174400/robot.xml")
        if not xml.is_file():
            self.skipTest("Local V3.1 XML is not present.")
        lengths = hulls.straight_lengths(xml)
        self.assertAlmostEqual(lengths["length_mm"], 500.0, places=6)
        self.assertAlmostEqual(lengths["reset_qpos0_mm"], 497.0, places=6)
        self.assertNotEqual(lengths["length_mm"], lengths["reset_qpos0_mm"])

    def test_generated_card_keeps_all_113_rows_and_declares_the_hard_limit(self):
        card = Path("logs/conti/experiments/sweep-v3.4-patterns-20261228/huellenvergleich.html")
        if not card.is_file():
            self.skipTest("Local V3.4 hull comparison card is not present.")
        html = card.read_text()
        data = hulls.extract_data(card)
        self.assertEqual(len(data["series"]), 113)
        self.assertAlmostEqual(data["length_mm"], 500.0, places=6)
        self.assertIn("const DATA =", html)
        self.assertIn('L = <span id="lengthLabel">500</span> mm', html)
        self.assertIn("qpos_spring", html)
        self.assertNotIn("SERIES_DATA", html)
        self.assertNotIn("HULL_JS", html)
        self.assertIn("v34_burst_hold_random", html)
        self.assertIn("v34_slow_fade_triangle", html)
        self.assertIn("v34_speed_fade_triangle", html)


if __name__ == "__main__":
    unittest.main()
