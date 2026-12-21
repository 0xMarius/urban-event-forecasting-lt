import functools
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

import main
from src import bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast

HAS_TABM = importlib.util.find_spec("tabm") is not None and importlib.util.find_spec("rtdl_num_embeddings") is not None

# (module, id columns, target column, time column)
PANELS = [
    (bpc_forecast, ["muni_id", "cat_id"], "count", "period"),
    (ket_forecast, ["label_id"], "count", "period"),
    (nvsc_forecast, ["muni_id", "diag_id"], "count", "period"),
    (notam_forecast, ["zone_id"], "active", "rezervation_date"),
]
N_PERIODS, PER_PERIOD = 10, 4


def synthetic(module, id_cols, target, time_col, periods, seed):
    rng = np.random.default_rng(seed)
    n = len(periods) * PER_PERIOD
    data = {c: rng.normal(size=n) for c in module.FEATURE_COLS}
    for c in id_cols:
        data[c] = rng.integers(0, 3, size=n)
    data[time_col] = np.repeat(periods, PER_PERIOD)
    data[target] = rng.integers(0, 2, size=n) if target == "active" else rng.poisson(3.0, size=n)
    return pl.DataFrame(data)


@unittest.skipUnless(HAS_TABM, "tabm / rtdl-num-embeddings are not installed")
class TabMPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_fitters_return_valid_predictions(self):
        from src import tabm_model
        quick = functools.partial(tabm_model.train_tabm, max_epochs=2, batch_size=16, verbose=0)
        for module, id_cols, target, time_col in PANELS:
            train = synthetic(module, id_cols, target, time_col, np.arange(N_PERIODS), 0)
            test = synthetic(module, id_cols, target, time_col, np.arange(N_PERIODS, N_PERIODS + 1), 1)
            ids = [np.arange(3)] * len(id_cols)
            for fitter in [module.fit_tabm, module.fit_mlp_plr]:
                with self.subTest(module=module.__name__, fitter=fitter.__name__), \
                        patch.object(tabm_model, "train_tabm", quick):
                    pred, _ = fitter(train, test, *ids)
                    self.assertEqual(pred.shape, (test.height,))
                    self.assertTrue(np.isfinite(pred).all())
                    if target == "active":
                        self.assertTrue(((pred >= 0) & (pred <= 1)).all())
                    else:
                        self.assertTrue((pred >= 0).all())


class MainWiringTests(unittest.TestCase):
    def test_names_colours_and_slow_models(self):
        self.assertEqual(main.MODEL_NAMES[5:8], ["CatBoost", "TabM", "MLP-PLR"])
        self.assertEqual(main.METHOD_COLORS["TabM"], "#be185d")
        self.assertEqual(main.METHOD_COLORS["MLP-PLR"], "#65a30d")
        import horizon_experiment
        self.assertLessEqual({"TabM", "MLP-PLR"}, horizon_experiment.SLOW_MODELS)


if __name__ == "__main__":
    unittest.main()
