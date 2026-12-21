"""Smoke tests for the cont_cols-parameterized fit_tabnet() wrappers in the
*_weather_forecast scripts: each must return finite, non-negative predictions
for every test row when cont_cols includes the weather feature columns."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

from src import bpc_weather_forecast, ket_weather_forecast, nvsc_weather_forecast, tabnet_model
from src.weather_data import WEATHER_FEATURE_COLS

N_TRAIN_PERIODS = 6
N_TEST_PERIODS = 2
WEATHER_COLS = WEATHER_FEATURE_COLS[:2]


def _panel(cont_cols, id_cols, n_ids):
    """id_cols x periods grid of random feature values, split chronologically."""
    rng = np.random.default_rng(0)
    rows = []
    for period in range(N_TRAIN_PERIODS + N_TEST_PERIODS):
        for values in itertools.product(*[range(n) for n in n_ids]):
            row = {c: float(rng.random() * 10) for c in cont_cols}
            row.update(dict(zip(id_cols, values)))
            row["period"] = period
            row["count"] = float(int(rng.random() * 20))
            rows.append(row)
    panel = pl.DataFrame(rows)
    train = panel.filter(pl.col("period") < N_TRAIN_PERIODS)
    test = panel.filter(pl.col("period") >= N_TRAIN_PERIODS)
    return train, test


class WeatherTabNetTests(unittest.TestCase):
    def _check(self, pred, n_test):
        self.assertEqual(pred.shape, (n_test,))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((pred >= 0).all())

    def test_nvsc_fit_tabnet(self):
        cont_cols = nvsc_weather_forecast.FEATURE_COLS + WEATHER_COLS
        train, test = _panel(cont_cols, ["muni_id", "diag_id"], [2, 2])
        ids = {0: 0, 1: 1}
        with patch.object(tabnet_model, "MAX_EPOCHS", 2):
            pred = nvsc_weather_forecast.fit_tabnet(train, test, cont_cols, ids, ids)
        self._check(pred, len(test))

    def test_bpc_fit_tabnet(self):
        cont_cols = bpc_weather_forecast.FEATURE_COLS + WEATHER_COLS
        train, test = _panel(cont_cols, ["muni_id", "cat_id"], [2, 2])
        ids = {0: 0, 1: 1}
        with patch.object(tabnet_model, "MAX_EPOCHS", 2):
            for granularity in ["category", "leaf"]:
                with self.subTest(granularity=granularity):
                    pred = bpc_weather_forecast.fit_tabnet(
                        train, test, cont_cols, ids, ids, granularity=granularity)
                    self._check(pred, len(test))

    def test_ket_fit_tabnet(self):
        cont_cols = ket_weather_forecast.FEATURE_COLS + WEATHER_COLS
        train, test = _panel(cont_cols, ["label_id"], [3])
        ids = {0: 0, 1: 1, 2: 2}
        with patch.object(tabnet_model, "MAX_EPOCHS", 2):
            for granularity in ["article", "part"]:
                with self.subTest(granularity=granularity):
                    pred = ket_weather_forecast.fit_tabnet(
                        train, test, cont_cols, ids, granularity=granularity)
                    self._check(pred, len(test))


if __name__ == "__main__":
    unittest.main()
