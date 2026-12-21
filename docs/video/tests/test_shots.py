"""Pure-function checks of the 3D shots (no rendering). Run with the Manim environment:
    "$PYM" -m unittest discover -s docs/video/tests -t docs/video"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import facts  # noqa: E402
import shots as S  # noqa: E402


class MapTests(unittest.TestCase):
    def test_heights(self):
        h = S.heights("nvsc")
        self.assertEqual(len(h), 60)
        self.assertAlmostEqual(max(h.values()), 1.2)
        self.assertTrue(all(v > 0 for v in h.values()))
        self.assertAlmostEqual(max(S.heights("bpc").values()), 1.2)

    def test_vilnius_on_screen(self):
        p = S.MAP_CAM.S(S.centre("Vilnius city municipality"))
        self.assertLess(abs(p[0]), 7.1)
        self.assertLess(abs(p[1]), 4.0)


class SkylineTests(unittest.TestCase):
    def test_bars_follow_skill(self):
        F = facts.Facts.load()
        bars = S.skyline_bars()
        self.assertGreater(len(bars), 50)
        for panel, method, x, y, h in bars:
            self.assertEqual(h > 0, F.skill(panel, method, "best-naive") > 0, (panel, method))
        row = [b for b in bars if b[0] == "BPC category"]
        self.assertEqual(max(row, key=lambda b: b[4])[1], "TabPFN-3.5")


class AirspaceTests(unittest.TestCase):
    def test_state_matches_data(self):
        z = facts.Facts.load().data("notam_zones")
        day0 = S.AIR_START
        self.assertEqual(S.airspace_state(day0), [x["active"][day0] for x in z["zones"]])

    def test_day_of_time(self):
        self.assertEqual(S.air_day(0.0), S.AIR_START)
        self.assertEqual(S.air_day(S.AIR_DT * 3 + 0.01), S.AIR_START + 3)


if __name__ == "__main__":
    unittest.main()
