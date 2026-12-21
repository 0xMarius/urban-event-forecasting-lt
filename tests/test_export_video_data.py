"""Checks the data exported for the explainer video (scripts/export_video_data.py -> docs/video/data/)."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "video" / "data"
sys.path.insert(0, str(ROOT / "src"))


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


@unittest.skipUnless((ROOT / "data" / "NVSC.csv").exists(), "local data/ not present")
class ExportTests(unittest.TestCase):
    def test_muni_totals_cover_the_map(self):
        m = load("muni_totals")
        self.assertEqual(len(m), 60)
        self.assertTrue(all(v["nvsc"] > 0 and v["bpc"] > 0 for v in m.values()))

    def test_nvsc_national_matches_panel(self):
        import nvsc_forecast
        panel, _, _ = nvsc_forecast.load_panel()
        n = load("nvsc_national")
        self.assertEqual(sum(n["cases"]), int(panel["count"].sum()))
        self.assertEqual(len(n["periods"]), len(n["labels"]))
        self.assertIn(n["test_from"], n["periods"])

    def test_panel_dims(self):
        d = load("panel_dims")
        self.assertEqual(d["NVSC"]["munis"], 61)  # includes the national "Lietuva" bucket; the map shows 60
        self.assertEqual(d["NVSC"]["diagnoses"], 94)

    def test_ket_grows(self):
        c = load("ket_national")["cases"]
        self.assertGreater(sum(c[-12:]) / 12, 3 * sum(c[:12]) / 12)

    def test_notam_zone_circles_cover_most_activity(self):
        z = load("notam_zones")
        with_circle = sum(sum(x["active"]) for x in z["zones"])
        self.assertGreaterEqual(with_circle / (with_circle + z["missing_active_days"]), 0.85)
        self.assertTrue(all(53.8 < x["lat"] < 56.5 and 20.5 < x["lon"] < 27.0 and x["r_km"] > 0 for x in z["zones"]))
        self.assertTrue(all(len(x["active"]) == len(z["days"]) for x in z["zones"]))

    def test_nvsc_series_has_test_predictions(self):
        s = load("nvsc_series")
        n_test = sum(p >= s["test_from"] for p in s["periods"])
        self.assertEqual(len(s["xgboost"]), n_test)
        self.assertEqual(len(s["persistence"]), n_test)


if __name__ == "__main__":
    unittest.main()
