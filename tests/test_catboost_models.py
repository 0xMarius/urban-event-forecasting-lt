import importlib.util
import unittest

import numpy as np
import polars as pl

import main
from src import bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast

ITERATIONS = 50  # small for speed; real runs use the CatBoost default
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None

# (module, id columns, target column)
PANELS = [
    (bpc_forecast, ["muni_id", "cat_id"], "count"),
    (ket_forecast, ["label_id"], "count"),
    (nvsc_forecast, ["muni_id", "diag_id"], "count"),
    (notam_forecast, ["zone_id"], "active"),
]


def synthetic(module, id_cols, target, n, seed):
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(size=n) for c in module.FEATURE_COLS}
    for c in id_cols:
        data[c] = rng.integers(0, 3, size=n)
    data[target] = rng.integers(0, 2, size=n) if target == "active" else rng.poisson(3.0, size=n)
    return pl.DataFrame(data)


def run(module, id_cols, target):
    train = synthetic(module, id_cols, target, 60, 0)
    test = synthetic(module, id_cols, target, 12, 1)
    args = (train, test, np.arange(3)) if target == "active" else (train, test)
    return module.fit_catboost(*args, iterations=ITERATIONS)[0]


@unittest.skipUnless(HAS_CATBOOST, "catboost is not installed")
class CatBoostTests(unittest.TestCase):
    def test_predictions_valid_and_reproducible(self):
        for module, id_cols, target in PANELS:
            with self.subTest(module=module.__name__):
                pred = run(module, id_cols, target)
                self.assertEqual(pred.shape, (12,))
                self.assertTrue(np.isfinite(pred).all())
                if target == "active":
                    self.assertTrue(((pred >= 0) & (pred <= 1)).all())
                else:
                    self.assertTrue((pred >= 0).all())
                np.testing.assert_array_equal(pred, run(module, id_cols, target))


class MainWiringTests(unittest.TestCase):
    def test_model_names_start_with_original_five(self):
        self.assertEqual(main.MODEL_NAMES[:5],
                         ["XGBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer"])
        self.assertEqual(main.BASE_MODEL_NAMES, main.MODEL_NAMES[:5])
        self.assertEqual(main.MODEL_NAMES[5], "CatBoost")
        self.assertEqual(main.METHOD_COLORS["CatBoost"], "#0891b2")


if __name__ == "__main__":
    unittest.main()
