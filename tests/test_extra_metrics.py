"""Extra metrics: the MASE scale uses training months only, the prediction store
round-trips, and scoring joins predictions to test rows by key and period."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl

from src import extra_metrics as em
from src import prediction_store as ps


class NaiveScaleTests(unittest.TestCase):
    def test_mean_absolute_step_over_training_months(self):
        panel = pl.DataFrame({"label": ["a"] * 5 + ["b"] * 5, "period": [1, 2, 3, 4, 5] * 2,
                              "count": [1, 3, 2, 100, 0, 5, 5, 5, 9, 9]})
        scale = dict(em.naive_scale(panel, ["label"], split_period=4).iter_rows())
        self.assertAlmostEqual(scale["a"], (2 + 1) / 2)  # periods 1-3 only; 100 is a test month
        self.assertAlmostEqual(scale["b"], 0.0)         # never changes in training

    def test_unsigned_counts_do_not_wrap(self):
        panel = pl.DataFrame({"label": ["a"] * 3, "period": [1, 2, 3],
                              "count": pl.Series([10, 4, 7], dtype=pl.UInt32)})
        scale = dict(em.naive_scale(panel, ["label"], split_period=4).iter_rows())
        self.assertAlmostEqual(scale["a"], (6 + 3) / 2)


class StoreAndScoreTests(unittest.TestCase):
    def test_round_trip_and_scores(self):
        panel = pl.DataFrame({"label": ["a"] * 4 + ["b"] * 4, "period": [1, 2, 3, 4] * 2,
                              "count": [2, 4, 4, 6, 0, 0, 0, 3]})
        test = panel.filter(pl.col("period") >= 3).with_columns(
            lag1=pl.col("count").shift(1).over("label"))
        test = test.with_columns(lag1=pl.Series([4, 4, 0, 0]))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ps, "PRED_DIR", Path(tmp)):
            ps.save_predictions("toy", "persistence", test, test["lag1"], ["label"])
            ps.save_predictions("toy", "model", test.reverse(), [3.0, 0.0, 6.0, 4.0], ["label"])
            loaded = ps.load_predictions("toy")
            self.assertEqual(set(loaded), {"persistence", "model"})
            with mock.patch.object(em, "load_predictions", ps.load_predictions):
                rows = {r["method"]: r for r in em.score_panel("toy", panel, test, ["label"])}
        model = rows["model"]
        # test rows a3=4, a4=6, b3=0, b4=3; model (joined back by key) predicts 4, 6, 0, 3 -> exact
        self.assertAlmostEqual(model["rmsle"], 0.0)
        self.assertAlmostEqual(model["rel_mae"], 0.0)
        self.assertAlmostEqual(rows["persistence"]["mase"], (0 / 2 + 2 / 2) / 2)  # b has no scale
        self.assertAlmostEqual(rows["persistence"]["mase_excluded_share"], 0.5)
        self.assertAlmostEqual(rows["persistence"]["rmsle_zero"], 0.0)

    def test_length_mismatch_rejected(self):
        test = pl.DataFrame({"label": ["a"], "period": [1]})
        with self.assertRaises(ValueError):
            ps.save_predictions("toy", "m", test, [1.0, 2.0], ["label"])


if __name__ == "__main__":
    unittest.main()
