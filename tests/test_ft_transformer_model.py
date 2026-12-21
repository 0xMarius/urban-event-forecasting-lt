import copy
import importlib
import runpy
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from src import bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast
from src import ft_transformer_model as ft

SMALL = dict(n_blocks=1, d_block=16, attention_n_heads=2,
             attention_dropout=0.0, ffn_dropout=0.0)
MODULES = [bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast]


class FTTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def arrays(self):
        rng = np.random.default_rng(42)
        cont = rng.normal(size=(19, 2)).astype(np.float32)
        cat = (np.arange(19) % 2).reshape(-1, 1)
        times = np.array([0] * 17 + [1] * 2)
        return cont, cat, times

    def train(self, task="regression", **kwargs):
        cont, cat, times = self.arrays()
        y = (np.arange(19) % 2).astype(float)
        return ft.train_ft_transformer(cont, y, cont[:3], cat, cat[:3], [2],
            task=task, train_times=times, max_epochs=2, batch_size=8,
            model_kwargs=SMALL, verbose=0, **kwargs)

    def test_complete_chronological_periods_and_daily_times(self):
        for periods in [np.arange(10), np.arange("2026-01-01", "2026-01-11", dtype="datetime64[D]")]:
            times = np.tile(periods, 3)
            fit, val = ft.train_val_split(times, 0.2)
            self.assertLess(times[fit].max(), times[val].min())
            self.assertEqual(len(val), 6)
            self.assertEqual(len(fit) + len(val), len(times))
        for bad in [[0, 0], [0, np.nan], np.array(["2026-01-01", "NaT"], dtype="datetime64[D]")]:
            with self.assertRaises(ValueError):
                ft.train_val_split(bad)

    def test_real_training_both_tasks_singleton_batches_and_reproducibility(self):
        for task in ["regression", "classification"]:
            with self.subTest(task=task):
                pred, model = self.train(task)
                self.assertEqual(pred.shape, (3,))
                self.assertTrue(np.isfinite(pred).all())
                self.assertEqual(len(model.history_), 2)
                self.assertGreater(model.history_[0]["loss"], 0)
                self.assertIn(model.best_epoch_, [1, 2])
                cont, cat, _ = self.arrays()
                np.testing.assert_allclose(pred, model.predict(cont[:3], cat[:3]))
                repeated, _ = self.train(task)
                np.testing.assert_array_equal(pred, repeated)
                if task == "classification":
                    self.assertTrue(((pred >= 0) & (pred <= 1)).all())

    def test_scaling_excludes_validation_and_test_and_best_checkpoint_restored(self):
        cont, cat, times = self.arrays()
        cont[-2:] = 1e5
        states = []
        original = ft.FittedFTTransformer._predict_tensors
        def capture(model, x_cont, x_cat):
            states.append(copy.deepcopy(model.network.state_dict()))
            return original(model, x_cont, x_cat)
        with patch.object(ft.FittedFTTransformer, "_predict_tensors", capture):
            pred, model = ft.train_ft_transformer(cont, np.arange(19) % 2,
                np.full((3, 2), -1e5, dtype=np.float32), cat, cat[:3], [2],
                train_times=times, max_epochs=3, batch_size=8, model_kwargs=SMALL, verbose=0)
        np.testing.assert_allclose(model.mean_, cont[:17].mean(0))
        np.testing.assert_allclose(model.scale_, cont[:17].std(0))
        selected = states[model.best_epoch_ - 1]
        for name, value in model.network.state_dict().items():
            torch.testing.assert_close(value, selected[name])
        self.assertTrue(np.isfinite(pred).all())

    def test_one_class_validation_uses_bce_and_stops_early(self):
        cont, cat, times = self.arrays()
        y = (np.arange(19) % 2).astype(float)
        y[-2:] = 0
        with patch.object(ft.FittedFTTransformer, "_predict_tensors",
                          return_value=np.array([0.5, 0.5], dtype=np.float32)):
            _, model = ft.train_ft_transformer(cont, y, cont[:2], cat, cat[:2], [2],
                task="classification", train_times=times, max_epochs=8, patience=1,
                model_kwargs=SMALL, verbose=0)
        self.assertEqual(model.validation_metric_, "bce")
        self.assertEqual(len(model.history_), 2)
        self.assertEqual(model.best_epoch_, 1)

    def test_invalid_targets_categories_and_numerical_only_features(self):
        cont, cat, times = self.arrays()
        for bad_y, bad_cat, task in [
            (np.zeros(19), cat, "classification"),
            (np.full(19, 0.5), cat, "classification"),
            (np.full(19, np.nan), cat, "regression"),
            (np.zeros(19), cat + 2, "regression"),
            (np.zeros(19), cat + 0.5, "regression"),
        ]:
            with self.subTest(task=task), self.assertRaises(ValueError):
                ft.train_ft_transformer(cont, bad_y, cont[:2], bad_cat, cat[:2], [2],
                    task=task, train_times=times, max_epochs=1, model_kwargs=SMALL, verbose=0)
        empty = np.empty((19, 0), dtype=np.int64)
        pred, _ = ft.train_ft_transformer(cont, np.ones(19), cont[:2], empty, empty[:2], [],
            train_times=times, max_epochs=1, model_kwargs=SMALL, verbose=0)
        self.assertEqual(pred.shape, (2,))

    def test_adapters_preserve_raw_features_ids_times_and_targets(self):
        for module, cats, task, time_col in [
            (bpc_forecast, ["muni_id", "cat_id"], "regression", "period"),
            (ket_forecast, ["label_id"], "regression", "period"),
            (nvsc_forecast, ["muni_id", "diag_id"], "regression", "period"),
            (notam_forecast, ["zone_id"], "classification", "rezervation_date"),
        ]:
            with self.subTest(dataset=module.__name__):
                data = {name: [1., 2., 3., 4.] for name in module.FEATURE_COLS}
                data.update({name: [0, 1, 0, 1] for name in cats})
                data[time_col] = [0, 0, 1, 1]
                target = "active" if task == "classification" else "count"
                data[target] = [0, 1, 0, 1]
                train = pl.DataFrame(data)
                def fake_train(x_cont, y, test_cont, x_cat, test_cat, cat_dims, task, *, train_times):
                    np.testing.assert_array_equal(x_cont, train.select(module.FEATURE_COLS).to_numpy())
                    np.testing.assert_array_equal(x_cat, train.select(cats).to_numpy())
                    np.testing.assert_array_equal(train_times, train[time_col].to_numpy())
                    expected = train[target].to_numpy()
                    np.testing.assert_allclose(y, expected if task == "classification" else np.log1p(expected))
                    self.assertEqual(cat_dims, [2] * len(cats))
                    return np.full(len(test_cont), .5 if task == "classification" else np.log1p(2.)), object()
                with patch.object(module, "train_ft_transformer", fake_train):
                    pred, _ = module.fit_ft_transformer(train, train.head(2), *[{0: 0, 1: 1} for _ in cats])
                np.testing.assert_allclose(pred, .5 if task == "classification" else 2.)

    def test_package_and_direct_script_imports_without_training(self):
        for module in MODULES:
            self.assertIs(module.train_ft_transformer, ft.train_ft_transformer)
        import sys
        from pathlib import Path
        with patch.object(sys, "path", [str(Path(ft.__file__).parent)] + sys.path):
            for module in MODULES:
                namespace = runpy.run_path(module.__file__, run_name="import_check")
                self.assertTrue(callable(namespace["fit_ft_transformer"]))
        main = importlib.import_module("main")
        self.assertEqual(main.METHOD_COLORS["FT-Transformer"], "#f59e0b")

    def test_risk_tables_and_charts_include_transformer_sums(self):
        import matplotlib.pyplot as plt
        for module, label in [(bpc_forecast, "category"), (ket_forecast, "label"),
                               (nvsc_forecast, "diagnosis")]:
            data = pl.DataFrame({"month": [1, 2], "savivaldybe": ["A", "B"],
                                 label: ["D1", "D2"], "mean_age": [20., 40.], "count": [1, 2]})
            pred = np.array([2., 4.])
            table = module.build_risk_table(data, pred, pred, pred, pred, pred)
            np.testing.assert_array_equal(table["ft_transformer"].to_numpy(), pred)
            kwargs = {} if module is nvsc_forecast else {"granularity": "category" if module is bpc_forecast else "article"}
            with patch.object(plt.Figure, "savefig"), patch.object(module.plt, "close"):
                module.plot_risk_breakdown(table, **kwargs)
                fig = plt.gcf()
                for ax in fig.axes:
                    self.assertEqual(len(ax.containers), 6)
                    self.assertEqual(ax.containers[-1].get_label(), "FT-Transformer")
                    self.assertAlmostEqual(sum(b.get_height() for b in ax.containers[-1]), pred.sum())
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
