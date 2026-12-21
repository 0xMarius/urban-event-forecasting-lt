"""
Test-set predictions per panel and method, for metrics computed after the fact
(src/extra_metrics.py: MASE, scores on zero and non-zero rows).

One parquet file per (panel, method) in results_local/predictions/<panel>/,
holding the series keys, `period` and `pred` (count scale) for every test row.
"""

import re
from pathlib import Path

import numpy as np
import polars as pl

PRED_DIR = Path("results_local/predictions")


def _path(panel, method):
    return PRED_DIR / panel / (re.sub(r"[^A-Za-z0-9_.-]+", "_", method).strip("_") + ".parquet")


def save_predictions(panel, method, test, pred, keys):
    """test: the panel's test rows; pred: predictions aligned with them."""
    pred = np.asarray(pred, dtype=float)
    if len(pred) != len(test):
        raise ValueError(f"{len(pred)} predictions for {len(test)} test rows")
    path = _path(panel, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    test.select(keys + ["period"]).with_columns(pred=pl.Series(pred), method=pl.lit(method)).write_parquet(path)
    return path


def load_predictions(panel):
    """{method: DataFrame(keys..., period, pred)} for every saved method of the panel."""
    out = {}
    for path in sorted((PRED_DIR / panel).glob("*.parquet")):
        df = pl.read_parquet(path)
        out[df["method"][0]] = df.drop("method")
    return out
