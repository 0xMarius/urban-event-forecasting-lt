"""
Time split, metrics and persistence baseline shared by the monthly count
panels: bpc_forecast.py, ket_forecast.py and nvsc_forecast.py.

Panels have a `period` column (year * 12 + month), a `count` target
and a `lag1` feature. NOTAM is daily and binary, so notam_forecast.py keeps its
own split and classification metrics.
"""

import numpy as np
import polars as pl

TEST_FRACTION = 0.2  # last 20% of months, by date, held out for testing


def split_point(panel, test_fraction=TEST_FRACTION):
    """First test period: the last `test_fraction` of months form the test set."""
    periods = panel["period"].unique().sort()
    return periods[-max(1, int(len(periods) * test_fraction))]


def time_split(panel, test_fraction=TEST_FRACTION, split_period=None):
    """Chronological split by period - last `test_fraction` of months is the test set.
    split_period pins the boundary explicitly (the horizon experiment passes the
    horizon=1 boundary so every horizon is scored on the same target months)."""
    if split_period is None:
        split_period = split_point(panel, test_fraction)
    train = panel.filter(pl.col("period") < split_period)
    test = panel.filter(pl.col("period") >= split_period)
    print(f"time_split: train {train.shape[0]} rows (< period {split_period}), "
          f"test {test.shape[0]} rows (>= period {split_period})")
    return train, test


def mae(y_pred, y_true):
    return float(np.mean(np.abs(y_pred - y_true)))


def rmse(y_pred, y_true):
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mape(y_pred, y_true, eps=1.0):
    # eps=1.0 (not 1e-6): these are integer counts, many of them 0 or small (rare
    # category x small municipality, rare-article tail), so a tiny epsilon blows up
    # into a meaningless multi-million-percent MAPE on exactly those rows.
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def skill_score(rmse_model, rmse_baseline):
    """Positive => model beats the naive baseline."""
    return 1.0 - (rmse_model / rmse_baseline)


def rmsle(y_pred, y_true):
    """RMSE in log1p space. All three panels are extremely skewed, so plain RMSE is
    dominated by how well a model tracks a handful of huge series:
      - BPC: median count ~2, max ~14000 (Vilnius's Policijos/BPC-GMP series);
      - KET: article 416 alone is ~3.6M of 7.8M citations, while rare kept articles
        sit just above the 500-citation floor;
      - NVSC: a few (Vilnius, common diagnosis) cells dwarf most others.
    RMSLE treats a relative miss the same regardless of series scale, and matches
    what the models are trained to minimize (log1p(count))."""
    return rmse(np.log1p(y_pred), np.log1p(y_true))


def naive_persistence(test):
    """Predict this month = the latest month known at the forecast origin (last month at
    horizon 1), for the same series."""
    return test["lag1"].to_numpy().astype(float)
