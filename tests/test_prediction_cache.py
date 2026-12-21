import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from src.prediction_cache import load_predictions, save_predictions


class PredictionCacheTests(unittest.TestCase):
    def test_round_trip_preserves_numeric_and_string_arrays(self):
        arrays = {
            "month": np.array([1, 2, 3]),
            "count": np.array([0.0, 5.5, 2000.0]),
            "tabnet_pred": np.array([0.1, 4.2, 1900.0]),
            "savivaldybe": np.array(["Vilnius", "Kaunas", "Klaipeda"]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preds.npz"
            save_predictions(path, **arrays)
            loaded = load_predictions(path)
            self.assertEqual(set(loaded), set(arrays))
            for name, expected in arrays.items():
                np.testing.assert_array_equal(loaded[name], expected)
                self.assertEqual(loaded[name].dtype, expected.dtype)

    def test_polars_string_columns_round_trip(self):
        # polars String -> .to_numpy() is object dtype, which np.savez would pickle.
        test = pl.DataFrame({"savivaldybe": ["Vilnius", "Kaunas"], "count": [3, 4]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preds.npz"
            save_predictions(path, savivaldybe=test["savivaldybe"].to_numpy(),
                             count=test["count"].to_numpy())
            loaded = load_predictions(path)
            self.assertEqual(loaded["savivaldybe"].tolist(), ["Vilnius", "Kaunas"])
            self.assertEqual(loaded["count"].tolist(), [3, 4])


if __name__ == "__main__":
    unittest.main()
