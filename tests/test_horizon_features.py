"""Direct multi-horizon features: lag1/rate3/total_lag1 come from origin t - h,
seasonal anchors stay fixed, out-of-range horizons are rejected, and the
pinned split keeps the same test periods at every horizon."""

import unittest
from datetime import date, timedelta

import polars as pl

import main
from src import notam_forecast, nvsc_forecast

N_PERIODS = 40


def _nvsc_panel():
    rows = [{"savivaldybe": m, "diagnosis": d, "period": p, "count": (p * 7 + i * 3) % 11}
            for i, (m, d) in enumerate([("A", "x"), ("A", "y"), ("B", "x")])
            for p in range(1, N_PERIODS + 1)]
    return pl.DataFrame(rows), ["x", "y"], ["A", "B"]


def _value(panel, muni, diag, period):
    return panel.filter((pl.col("savivaldybe") == muni) & (pl.col("diagnosis") == diag)
                        & (pl.col("period") == period))["count"].item()


class HorizonFeatureTests(unittest.TestCase):
    def test_lags_come_from_forecast_origin(self):
        panel, diagnoses, municipalities = _nvsc_panel()
        for h in (1, 3, 12):
            feats, _, _ = nvsc_forecast.add_features(panel, diagnoses, municipalities, horizon=h)
            row = feats.filter((pl.col("savivaldybe") == "A") & (pl.col("diagnosis") == "y")
                               & (pl.col("period") == 30)).row(0, named=True)
            self.assertEqual(row["lag1"], _value(panel, "A", "y", 30 - h))
            self.assertEqual(row["lag2"], _value(panel, "A", "y", 30 - h - 1))
            self.assertEqual(row["lag12"], _value(panel, "A", "y", 18))  # seasonal anchor fixed
            expected_rate3 = sum(_value(panel, "A", "y", 30 - h - k) for k in range(3)) / 3
            self.assertAlmostEqual(row["rate3"], expected_rate3)
            expected_total = panel.filter(pl.col("period") == 30 - h)["count"].sum()
            self.assertEqual(row["total_lag1"], expected_total)

    def test_out_of_range_horizon_rejected(self):
        panel, diagnoses, municipalities = _nvsc_panel()
        for h in (0, nvsc_forecast.MAX_HORIZON + 1):
            with self.assertRaises(ValueError):
                nvsc_forecast.add_features(panel, diagnoses, municipalities, horizon=h)
        with self.assertRaises(ValueError):
            notam_forecast.add_features(pl.DataFrame({"zone_name": ["z"], "rezervation_date": [date(2025, 1, 1)],
                                                      "active": [1]}), horizon=8)

    def test_pinned_split_keeps_test_periods(self):
        panel, diagnoses, municipalities = _nvsc_panel()
        args = (panel, diagnoses, municipalities)
        _, _, test1 = main._features_and_split(nvsc_forecast.add_features, nvsc_forecast.split_point,
                                               nvsc_forecast.time_split, args, {}, 1)
        for h in (3, 12):
            _, train, test = main._features_and_split(nvsc_forecast.add_features, nvsc_forecast.split_point,
                                                      nvsc_forecast.time_split, args, {}, h)
            self.assertEqual(sorted(test["period"].unique()), sorted(test1["period"].unique()))
            self.assertLess(train["period"].max(), test["period"].min())

    def test_notam_lags_come_from_forecast_origin(self):
        start = date(2025, 1, 1)
        days = [start + timedelta(days=i) for i in range(60)]
        panel = pl.DataFrame({"zone_name": ["z"] * 60, "rezervation_date": days,
                              "active": [int(i % 3 == 0) for i in range(60)]})
        feats, _ = notam_forecast.add_features(panel, horizon=3)
        row = feats.filter(pl.col("rezervation_date") == days[45]).row(0, named=True)
        self.assertEqual(row["lag1"], int(42 % 3 == 0))
        self.assertEqual(row["lag7"], int(38 % 3 == 0))
        self.assertAlmostEqual(row["rate7"], sum(int(i % 3 == 0) for i in range(36, 43)) / 7)


if __name__ == "__main__":
    unittest.main()
