import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from src import bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast, tabnet_model


class TabNetTests(unittest.TestCase):
    def test_validation_keeps_whole_periods_for_series_grouped_rows(self):
        times = np.tile(np.arange(10), 3)
        fit, val = tabnet_model.train_val_split(times, 0.2)
        self.assertEqual(set(times[fit]), set(range(8)))
        self.assertEqual(set(times[val]), {8, 9})
        self.assertLess(times[fit].max(), times[val].min())
        self.assertEqual(len(fit) + len(val), len(times))

    def test_package_adapters_share_one_training_module(self):
        for module in [bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast]:
            self.assertIs(module.train_tabnet, tabnet_model.train_tabnet)

    def test_daily_validation(self):
        days = np.tile(np.arange("2026-01-01", "2026-01-11", dtype="datetime64[D]"), 2)
        fit, val = tabnet_model.train_val_split(days)
        self.assertLess(days[fit].max(), days[val].min())
        self.assertEqual(len(val), 2)

    def test_rejects_one_training_period(self):
        with self.assertRaises(ValueError):
            tabnet_model.train_val_split([1, 1, 1])

    def test_small_batches_train_and_predict_for_both_tasks(self):
        # 17 fit rows: an 8-row batch would leave a singleton; 7 avoids it.
        rng = np.random.default_rng(42)
        x = np.column_stack([rng.normal(size=(19, 2)), np.arange(19) % 2]).astype(np.float32)
        times = np.array([0] * 17 + [1] * 2)
        for task in ["regression", "classification"]:
            y = (np.arange(19) % 2).astype(float)
            with self.subTest(task=task), patch.object(tabnet_model, "MAX_EPOCHS", 2), patch.object(tabnet_model, "BATCH_SIZE", 8):
                pred, model = tabnet_model.train_tabnet(
                    x, y, x[:3], [2], [2], [2], task=task, train_times=times,
                )
                self.assertEqual(pred.shape, (3,))
                self.assertTrue(np.isfinite(pred).all())
                self.assertEqual(model.batch_size, 7)
                self.assertFalse(model.drop_last)
                self.assertEqual(len(model.history["loss"]), 2)
                self.assertGreater(max(model.history["loss"]), 0)
                if task == "classification":
                    self.assertTrue(((0 <= pred) & (pred <= 1)).all())

    def test_single_class_validation_uses_accuracy(self):
        x = np.arange(24, dtype=np.float32).reshape(12, 2)
        times = np.array([0] * 10 + [1] * 2)
        y = np.array([0, 1] * 5 + [0, 0])
        with patch.object(tabnet_model, "MAX_EPOCHS", 2):
            pred, model = tabnet_model.train_tabnet(
                x, y, x[:2], [], [], [], task="classification", train_times=times,
            )
        self.assertIn("validation_accuracy", model.history.history)
        self.assertTrue(np.isfinite(pred).all())

    def test_nvsc_risk_chart_has_all_models_and_correct_grouped_sums(self):
        data = pl.DataFrame({
            "month": [1, 1, 2], "savivaldybe": ["A", "A", "B"],
            "diagnosis": ["D1", "D2", "D1"], "count": [1, 2, 3],
        })
        pred = np.array([2., 4., 6.])
        table = nvsc_forecast.build_risk_table(data, pred, pred, pred, pred)
        np.testing.assert_array_equal(table["tabnet"].to_numpy(), pred)
        with tempfile.TemporaryDirectory() as tmp, patch.object(nvsc_forecast.plt, "close"):
            out = nvsc_forecast.plot_risk_breakdown(table, out_path=Path(tmp) / "risk.png")
            fig = nvsc_forecast.plt.gcf()
            self.assertTrue(out.is_file())
            for ax in fig.axes:
                self.assertEqual(len(ax.containers), 5)
                self.assertEqual(ax.containers[-1].get_label(), "TabNet")
                self.assertAlmostEqual(sum(bar.get_height() for bar in ax.containers[-1]), pred.sum())
        nvsc_forecast.plt.close(fig)

    def test_extreme_predictions_remain_visible_without_clipping(self):
        data = pl.DataFrame({
            "month": [1, 2], "savivaldybe": ["A", "B"],
            "diagnosis": ["D1", "D2"], "count": [1, 2],
        })
        ordinary = np.array([1., 2.])
        extreme = np.array([1e13, 2.])
        table = nvsc_forecast.build_risk_table(data, ordinary, ordinary, ordinary, extreme)
        with tempfile.TemporaryDirectory() as tmp, patch.object(nvsc_forecast.plt, "close"):
            nvsc_forecast.plot_risk_breakdown(table, out_path=Path(tmp) / "risk.png")
            fig = nvsc_forecast.plt.gcf()
            for ax in fig.axes:
                self.assertEqual(ax.get_yscale(), "symlog")
                self.assertAlmostEqual(max(bar.get_height() for bar in ax.containers[-1]), 1e13)
        nvsc_forecast.plt.close(fig)

    def test_dataset_adapters_preserve_categorical_ids_times_and_target_space(self):
        for module, categories, task, time_col in [
            (bpc_forecast, ["muni_id", "cat_id"], "regression", "period"),
            (ket_forecast, ["label_id"], "regression", "period"),
            (nvsc_forecast, ["muni_id", "diag_id"], "regression", "period"),
            (notam_forecast, ["zone_id"], "classification", "rezervation_date"),
        ]:
            with self.subTest(dataset=module.__name__):
                data = {name: [0., 1., 2., 3.] for name in module.FEATURE_COLS}
                data.update({name: [0, 1, 0, 1] for name in categories})
                data[time_col] = [0, 0, 1, 1]
                data["active" if task == "classification" else "count"] = [0, 1, 0, 1]
                train = pl.DataFrame(data)
                test = train.head(2)
                def fake_train(x_train, y_train, x_test, cat_idxs, cat_dims, cat_emb_dim, task, *, train_times, params=None):
                    # params=None resolves to the adapter's tuned TABNET_PARAMS.
                    if module is bpc_forecast:
                        self.assertEqual(params, module.TABNET_PARAMS["category"])
                    elif module is ket_forecast:
                        self.assertEqual(params, module.TABNET_PARAMS["article"])
                    else:
                        self.assertEqual(params, module.TABNET_PARAMS)
                    self.assertEqual(x_train.dtype, np.float32)
                    self.assertEqual(cat_idxs, list(range(len(module.FEATURE_COLS), x_train.shape[1])))
                    self.assertEqual(cat_dims, [2] * len(categories))
                    np.testing.assert_array_equal(train_times, train[time_col].to_numpy())
                    np.testing.assert_array_equal(x_train[:, cat_idxs], train.select(categories).to_numpy())
                    raw_y = train["active" if task == "classification" else "count"].to_numpy()
                    np.testing.assert_allclose(y_train, raw_y if task == "classification" else np.log1p(raw_y))
                    return np.full(len(x_test), 0.5 if task == "classification" else np.log1p(2.)), object()
                with patch.object(module, "train_tabnet", fake_train):
                    pred, _ = module.fit_tabnet(train, test, *[{0: 0, 1: 1} for _ in categories])
                np.testing.assert_allclose(pred, 0.5 if task == "classification" else 2.)

    def test_fit_tabnet_defaults_to_tuned_params_and_explicit_params_override(self):
        for module, categories, task, time_col, granularity in [
            (bpc_forecast, ["muni_id", "cat_id"], "regression", "period", "category"),
            (bpc_forecast, ["muni_id", "cat_id"], "regression", "period", "leaf"),
            (ket_forecast, ["label_id"], "regression", "period", "article"),
            (ket_forecast, ["label_id"], "regression", "period", "part"),
            (nvsc_forecast, ["muni_id", "diag_id"], "regression", "period", None),
            (notam_forecast, ["zone_id"], "classification", "rezervation_date", None),
        ]:
            with self.subTest(dataset=module.__name__, granularity=granularity):
                data = {name: [0., 1., 2., 3.] for name in module.FEATURE_COLS}
                data.update({name: [0, 1, 0, 1] for name in categories})
                data[time_col] = [0, 0, 1, 1]
                data["active" if task == "classification" else "count"] = [0, 1, 0, 1]
                train = pl.DataFrame(data)
                test = train.head(2)
                seen = []
                def fake_train(*args, params=None, **kwargs):
                    seen.append(params)
                    return np.zeros(2), object()
                ids = [{0: 0, 1: 1} for _ in categories]
                kwargs = {"granularity": granularity} if granularity else {}
                with patch.object(module, "train_tabnet", fake_train):
                    module.fit_tabnet(train, test, *ids, **kwargs)
                    module.fit_tabnet(train, test, *ids, params={"lr": 0.005}, **kwargs)
                    module.fit_tabnet(train, test, *ids, params={}, **kwargs)
                expected = module.TABNET_PARAMS[granularity] if granularity else module.TABNET_PARAMS
                self.assertEqual(seen, [expected, {"lr": 0.005}, {}])


if __name__ == "__main__":
    unittest.main()
