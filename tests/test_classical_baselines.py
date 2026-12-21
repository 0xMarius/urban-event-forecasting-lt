"""Classical baselines: Croston/TSB recursions by hand, AutoETS edge cases, and
causality (a forecast never changes when later values change)."""

import unittest

import numpy as np
import polars as pl

from src import classical_baselines as cb


class RecursionTests(unittest.TestCase):
    def test_croston_by_hand(self):
        x = np.array([0, 4, 0, 0, 2], dtype=float)
        # t=1: first demand z=4, interval p=2 -> forecast 2 from t=2.
        # t=4: z = 4 + 0.1*(2-4) = 3.8, p = 2 + 0.1*(3-2) = 2.1.
        np.testing.assert_allclose(cb.croston(np.append(x, 0)), [0, 0, 2, 2, 2, 3.8 / 2.1])

    def test_tsb_by_hand(self):
        x = np.array([0, 4, 0, 2, 0], dtype=float)
        # t=1: init z=4, prob=1/2. t=2: prob=0.45. t=3: prob=0.505, z=3.8.
        np.testing.assert_allclose(cb.tsb(x), [0, 0, 2.0, 0.45 * 4, 0.505 * 3.8])

    def test_all_zero_history_predicts_zero(self):
        self.assertTrue((cb.croston(np.zeros(6)) == 0).all())
        self.assertTrue((cb.tsb(np.zeros(6)) == 0).all())


class AutoEtsTests(unittest.TestCase):
    def test_constant_training_series_is_left_to_pooled_ses(self):
        pred, status, alpha = cb.auto_ets(np.array([3, 3, 3, 3, 3, 9, 1], dtype=float), n_train=5)
        self.assertEqual(status, "constant")
        self.assertIsNone(pred)
        self.assertTrue(np.isnan(alpha))

    def test_ses_from_updates_with_actuals(self):
        x = np.array([0, 0, 0, 7, 7], dtype=float)  # series that starts in the test period
        pred = cb.ses_from(x, n_train=3, alpha=0.5)
        np.testing.assert_allclose(pred, [0.0, np.expm1(0.5 * np.log1p(7))])
        np.testing.assert_allclose(cb.ses_from(x, n_train=3, alpha=1.0), [0, 7])  # alpha 1 = persistence

    def test_seasonal_candidates_need_two_years(self):
        self.assertFalse(any(s[2] for s in cb.ets_candidates(14)))
        self.assertTrue(any(s[2] for s in cb.ets_candidates(40)))

    def test_output_length_and_finite(self):
        rng = np.random.default_rng(0)
        x = np.round(50 + 10 * np.sin(np.arange(60) * 2 * np.pi / 12) + rng.normal(0, 3, 60))
        pred, status, alpha = cb.auto_ets(x, n_train=48)
        self.assertEqual(len(pred), 12)
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(status.startswith("ETS("), status)


class CausalityTests(unittest.TestCase):
    def test_forecasts_ignore_later_values(self):
        rng = np.random.default_rng(1)
        x = rng.poisson(20, 40).astype(float)
        changed = x.copy()
        changed[-1] = 500.0  # only the last test value differs
        n_train = 30
        for name, fn in [("Croston", lambda s: cb.croston(s)[n_train:]),
                         ("TSB", lambda s: cb.tsb(s)[n_train:]),
                         ("AutoETS", lambda s: cb.auto_ets(s, n_train)[0])]:
            with self.subTest(method=name):
                np.testing.assert_allclose(fn(x)[:-1], fn(changed)[:-1])


class AlignmentTests(unittest.TestCase):
    def test_predictions_join_back_to_test_rows(self):
        panel = pl.DataFrame({"label": ["a"] * 5 + ["b"] * 5, "period": [1, 2, 3, 4, 5] * 2,
                              "count": [1, 2, 3, 4, 5, 0, 0, 7, 0, 0]})
        series = cb.series_arrays(panel, ["label"], split_period=4)
        self.assertEqual([s[2] for s in series], [3, 3])
        preds = [np.array([10.0, 11.0]), np.array([20.0, 21.0])]
        frame = cb.predictions_frame(series, preds, ["label"])
        test = panel.filter(pl.col("period") >= 4).with_columns(lag1=pl.lit(0)).reverse()
        pred, y = cb.score_against_test(test, frame, ["label"])
        np.testing.assert_allclose(pred, [21, 20, 11, 10])
        np.testing.assert_allclose(y, [0, 0, 5, 4])


if __name__ == "__main__":
    unittest.main()
