"""Tests for exog_correlations (deseasonalized correlations + BH q-values)
and air_quality_data's Spinta paging/parsing helpers (stubbed, no network)."""

import unittest

import numpy as np
import polars as pl

from src import air_quality_data, exog_correlations, weather_data

N_MONTHS = 60
PERIODS = np.arange(24200, 24200 + N_MONTHS)  # year*12+month encoding: consecutive ints = consecutive months


def _panel(group_series):
    rows = []
    for group, series in group_series.items():
        for period, count in zip(PERIODS, series):
            rows.append({"grp": group, "period": int(period), "count": float(count)})
    return pl.DataFrame(rows)


def _exog(series):
    return pl.DataFrame({"period": PERIODS, "xvar": series.astype(float)})


def _corr_for(panel, exog, deseasonalize):
    table = exog_correlations.series_exog_correlations(
        panel, exog, ["xvar"], "grp", lags=(0,), min_overlap_months=20,
        deseasonalize=deseasonalize,
    )
    assert table.height == 1, table
    return table["corr"][0]


class DeseasonalizedCorrelationTests(unittest.TestCase):
    def test_pure_seasonal_pair_dies_after_deseasonalization(self):
        rng = np.random.default_rng(0)
        season = np.sin(2 * np.pi * np.arange(N_MONTHS) / 12)
        count = 100 + 50 * season + rng.normal(0, 2, N_MONTHS)
        xvar = 10 + 8 * season + rng.normal(0, 0.5, N_MONTHS)
        panel = _panel({"g1": count})
        self.assertGreater(_corr_for(panel, _exog(xvar), False), 0.8)
        self.assertLess(abs(_corr_for(panel, _exog(xvar), True)), 0.3)

    def test_shared_nonseasonal_component_survives(self):
        rng = np.random.default_rng(1)
        season = np.sin(2 * np.pi * np.arange(N_MONTHS) / 12)
        common = np.cumsum(rng.normal(0, 1, N_MONTHS))  # random walk: not seasonal, not linear
        count = 100 + 50 * season + 5 * common + rng.normal(0, 1, N_MONTHS)
        xvar = 10 - 6 * season + 2 * common + rng.normal(0, 0.5, N_MONTHS)
        panel = _panel({"g1": count})
        self.assertGreater(_corr_for(panel, _exog(xvar), True), 0.5)

    def test_q_value_bounds_and_ordering(self):
        rng = np.random.default_rng(2)
        series = {
            g: rng.normal(50, 10, N_MONTHS) + np.sin(2 * np.pi * np.arange(N_MONTHS) / 12) * 20
            for g in ["g1", "g2", "g3"]
        }
        xvar = rng.normal(0, 1, N_MONTHS) + np.sin(2 * np.pi * np.arange(N_MONTHS) / 12)
        table = exog_correlations.series_exog_correlations(
            _panel(series), _exog(xvar), ["xvar"], "grp",
            lags=(0, 1), min_overlap_months=20,
        )
        self.assertEqual(table.height, 6)
        p = table["p_value"].to_numpy()
        q = table["q_value"].to_numpy()
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertTrue(((q >= 0) & (q <= 1)).all())
        self.assertTrue((q >= p - 1e-12).all())


class WeatherCorrelationRegressionTests(unittest.TestCase):
    def test_series_weather_correlations_unchanged_on_tiny_panel(self):
        periods = np.arange(24200, 24200 + 30)
        count = 100 + 10 * np.sin(2 * np.pi * np.arange(30) / 12)
        panel = pl.DataFrame({
            "grp": ["g1"] * 30, "period": periods.tolist(), "count": count.tolist(),
        })
        national_monthly = pl.DataFrame({
            "period": periods.tolist(),
            "oro_temp": (5 + 15 * np.sin(2 * np.pi * np.arange(30) / 12)).tolist(),
            "santyk_oro_dregme": np.full(30, 70.0).tolist(),
            "kritutliu_kiekis": np.linspace(0.5, 2.5, 30).tolist(),
        })
        table = weather_data.series_weather_correlations(
            panel, national_monthly, "grp", lags=(0, 1), min_overlap_months=10)
        self.assertEqual(table.columns, ["grp", "weather_var", "lag", "corr", "n_months"])
        self.assertEqual(table.filter(pl.col("lag") == 0)["n_months"].to_list(), [30, 30])
        self.assertEqual(table.filter(pl.col("lag") == 1)["n_months"].to_list(), [29, 29])
        lag0_temp = table.filter((pl.col("weather_var") == "oro_temp") & (pl.col("lag") == 0))
        expected = np.corrcoef(count, national_monthly["oro_temp"].to_numpy())[0, 1]
        self.assertAlmostEqual(lag0_temp["corr"][0], expected, places=9)
        # constant weather var -> non-finite corr dropped, only 2 vars x 2 lags remain
        self.assertEqual(table.height, 4)


class SpintaPagingTests(unittest.TestCase):
    def test_jsonl_rows_and_next_page_token(self):
        body = '{"a": 1}\n{"a": 2, "_page": {"next": "dG9rZW49"}}\n'
        rows = air_quality_data._jsonl_rows(body)
        self.assertEqual(len(rows), 2)
        self.assertEqual(air_quality_data._next_page_token(rows), "dG9rZW49")
        self.assertIsNone(air_quality_data._next_page_token([{"a": 1}]))

    def test_iter_averages_follows_quoted_page_token(self):
        page1 = '{"id": "1"}\n{"id": "2", "_page": {"next": "dG9rZW49"}}\n'
        page2 = '{"id": "3"}\n'
        calls = []

        def fake_fetch(url):
            calls.append(url)
            return page2 if len(calls) == 2 else page1

        rows = list(air_quality_data._iter_averages("00101", fetch=fake_fetch))
        self.assertEqual([r["id"] for r in rows], ["1", "2", "3"])
        self.assertEqual(len(calls), 2)
        self.assertIn('code_combi="00101"', calls[0])
        self.assertIn('page("dG9rZW49")', calls[1])  # token quoted, '=' safe


if __name__ == "__main__":
    unittest.main()
