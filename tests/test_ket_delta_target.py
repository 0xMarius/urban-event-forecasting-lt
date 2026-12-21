"""KET change-target experiment: the target transform inverts exactly, a zero
change prediction is persistence, and the out-of-range flag uses train only."""

import unittest

import numpy as np
import polars as pl

from src import ket_delta_target as kd


class TargetTransformTests(unittest.TestCase):
    def setUp(self):
        self.count = np.array([0, 3, 10, 250, 7], dtype=float)
        self.lag1 = np.array([5, 0, 12, 200, 7], dtype=float)

    def test_round_trip(self):
        for target in kd.TARGETS:
            y = kd.encode_target(self.count, self.lag1, target)
            np.testing.assert_allclose(kd.decode_target(y, self.lag1, target), self.count, atol=1e-9)

    def test_zero_change_is_persistence(self):
        pred = kd.decode_target(np.zeros(len(self.lag1)), self.lag1, "delta")
        np.testing.assert_allclose(pred, self.lag1)

    def test_predictions_are_non_negative(self):
        pred = kd.decode_target(np.full(len(self.lag1), -50.0), self.lag1, "delta")
        self.assertTrue((pred >= 0).all())

    def test_unknown_target_rejected(self):
        with self.assertRaises(ValueError):
            kd.encode_target(self.count, self.lag1, "ratio")
        with self.assertRaises(ValueError):
            kd.decode_target(self.count, self.lag1, "ratio")


class OutOfRangeTests(unittest.TestCase):
    def test_flags_rows_outside_train_min_max_per_label(self):
        train = pl.DataFrame({"label": ["a", "a", "b", "b"], "count": [10, 20, 100, 200]})
        test = pl.DataFrame({"label": ["b", "a", "a", "a", "b"], "count": [300, 15, 21, 10, 50]})
        np.testing.assert_array_equal(kd.out_of_range_mask(train, test), [True, False, True, False, True])


if __name__ == "__main__":
    unittest.main()
