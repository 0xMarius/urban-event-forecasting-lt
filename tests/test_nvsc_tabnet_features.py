"""Regression tests for the NVSC TabNet ~1e13-count blow-up: the count-valued
lag/total features are log1p()d before standardizing (LOG_FEATURE_COLS) so the
biggest Vilnius-scale series no longer feeds z-scores of tens into TabNet's
unbounded output."""

import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

from src import nvsc_forecast, tabnet_model

N_SMALL_MUNIS = 10
N_DIAGS = 20
N_TRAIN_PERIODS = 20
N_TEST_PERIODS = 4
HEAVY_COUNT = 2000.0


def _synthetic_panel():
    """201 series x 24 periods: 200 small series with counts spread over 0-10
    plus one heavy series pinned at ~2000 cases, mimicking the real panel's
    (Vilnius, gastroenteritis) cell that used to produce z-scores of tens."""
    rows = []
    for muni_id in range(N_SMALL_MUNIS + 1):
        for diag_id in range(N_DIAGS):
            heavy = muni_id == N_SMALL_MUNIS and diag_id == 0
            for period in range(N_TRAIN_PERIODS + N_TEST_PERIODS):
                if heavy:
                    count = HEAVY_COUNT + (period % 3) * 100.0
                else:
                    count = float((muni_id * 7 + diag_id * 3 + period) % 11)
                rows.append({
                    "period": period,
                    "month": period % 12 + 1,
                    "count": count,
                    "lag1": count,
                    "lag2": count,
                    "lag12": count,
                    "rate3": count,
                    "total_lag1": 2500.0 + period * 10.0,
                    "diag_month_share": 0.05 + (period % 12) * 0.01,
                    "muni_id": muni_id,
                    "diag_id": diag_id,
                })
    panel = pl.DataFrame(rows)
    train = panel.filter(pl.col("period") < N_TRAIN_PERIODS)
    test = panel.filter(pl.col("period") >= N_TRAIN_PERIODS)
    muni_ids = {m: m for m in range(N_SMALL_MUNIS + 1)}
    diag_ids = {d: d for d in range(N_DIAGS)}
    return train, test, muni_ids, diag_ids


class NvscTabNetFeatureTests(unittest.TestCase):
    def test_log_transformed_features_keep_z_scores_small(self):
        train, test, _, _ = _synthetic_panel()
        x_train, x_test = nvsc_forecast._tabnet_features(train, test)
        self.assertEqual(x_train.shape, (train.shape[0], len(nvsc_forecast.FEATURE_COLS) + 2))
        self.assertEqual(x_train.dtype, np.float32)
        # Continuous columns: every standardized value stays modest even on the
        # ~2000-case series (raw counts would give z-scores of tens).
        log_idx = [nvsc_forecast.FEATURE_COLS.index(c) for c in nvsc_forecast.LOG_FEATURE_COLS]
        self.assertLess(np.abs(x_train[:, log_idx]).max(), 10)
        self.assertLess(np.abs(x_test[:, log_idx]).max(), 10)
        # Categorical id columns still appended raw, in order.
        np.testing.assert_array_equal(
            x_train[:, len(nvsc_forecast.FEATURE_COLS):],
            train.select(["muni_id", "diag_id"]).to_numpy(),
        )
        # month and diag_month_share are standardized but NOT log1p'd: month
        # must equal plain (raw - mu) / sigma of the untransformed column.
        month_col = nvsc_forecast.FEATURE_COLS.index("month")
        raw_month = train["month"].to_numpy().astype(float)
        mu, sigma = raw_month.mean(), raw_month.std()
        np.testing.assert_allclose(x_train[:, month_col], (raw_month - mu) / sigma, atol=1e-5)

    def test_fit_tabnet_predictions_stay_bounded_on_heavy_series(self):
        train, test, muni_ids, diag_ids = _synthetic_panel()
        # params={} exercises the log-scaled features under the library defaults
        # regardless of the tuned TABNET_PARAMS constant.
        with patch.object(tabnet_model, "MAX_EPOCHS", 2):
            pred, model = nvsc_forecast.fit_tabnet(train, test, muni_ids, diag_ids, params={})
        self.assertEqual(pred.shape, (test.shape[0],))
        self.assertTrue(np.isfinite(pred).all())
        max_train = train["count"].max()
        self.assertLess(pred.max(), 20 * max_train)


if __name__ == "__main__":
    unittest.main()
