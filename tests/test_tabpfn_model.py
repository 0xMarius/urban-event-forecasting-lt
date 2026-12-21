import importlib.util
import unittest
from unittest import mock

import numpy as np
import polars as pl

import main
from src import bpc_forecast, ket_forecast, notam_forecast, nvsc_forecast
from src import tabpfn_model
from src.tabpfn_model import MAX_CONTEXT, select_context, train_tabpfn, weights_cached

HAS_TABPFN = importlib.util.find_spec("tabpfn") is not None


class SelectContextTests(unittest.TestCase):
    def test_default_cap(self):
        self.assertEqual(MAX_CONTEXT, 50_000)

    def test_returns_everything_under_the_cap(self):
        times = np.repeat(np.arange(5), 4)
        np.testing.assert_array_equal(select_context(times, 20), np.arange(20))
        np.testing.assert_array_equal(select_context(times, 100), np.arange(20))

    def test_keeps_the_latest_whole_periods(self):
        times = np.repeat(np.arange(10), 4)
        rows = select_context(times, 14)  # 3 periods of 4 rows fit, a 4th would not
        np.testing.assert_array_equal(rows, np.arange(28, 40))
        self.assertEqual(set(times[rows]), {7, 8, 9})

    def test_unequal_periods_and_unsorted_rows(self):
        times = np.array([3, 1, 3, 2, 1, 1, 3, 2, 3])  # sizes: 1->3, 2->2, 3->4
        rows = select_context(times, 7)  # 3 (4) + 2 (2) = 6 fit; adding 1 (3) would not
        self.assertEqual(set(times[rows]), {2, 3})
        self.assertEqual(len(rows), 6)
        self.assertTrue((np.diff(rows) > 0).all())
        self.assertLessEqual(len(select_context(times, 5)), 5)

    def test_never_exceeds_cap_and_rejects_oversized_period(self):
        times = np.repeat(np.arange(6), 5)
        for cap in range(5, 30):
            self.assertLessEqual(len(select_context(times, cap)), cap)
        with self.assertRaises(ValueError):
            select_context(times, 4)


class WiringTests(unittest.TestCase):
    def test_registered_with_name_and_colour(self):
        self.assertEqual(main.MODEL_NAMES[-6:], ["CatBoost", "TabM", "MLP-PLR", "TabPFN", "TabPFN-3.5", "TabPFN-4"])
        self.assertEqual(main.METHOD_COLORS["TabPFN-4"], "#7c3aed")
        import horizon_experiment as he
        self.assertIn("TabPFN-4", he.SLOW_MODELS)
        self.assertEqual(main.METHOD_COLORS["TabPFN"], "#78350f")
        self.assertEqual(main.METHOD_COLORS["TabPFN-3.5"], "#d97706")
        import horizon_experiment
        self.assertIn("TabPFN", horizon_experiment.SLOW_MODELS)
        self.assertIn("TabPFN-3.5", horizon_experiment.SLOW_MODELS)
        for module in (bpc_forecast, ket_forecast, nvsc_forecast, notam_forecast):
            self.assertTrue(callable(module.fit_tabpfn))


class FakeEstimator:
    """Stands in for TabPFNRegressor/Classifier; records how it was built and fitted."""
    instances = []
    classes_ = np.array([0, 1])

    @classmethod
    def create_default_for_version(cls, version, **kwargs):
        obj = cls()
        obj.version, obj.kwargs = version, kwargs
        cls.instances.append(obj)
        return obj

    def fit(self, x, y):
        self.x, self.y = x, y

    def predict(self, x):
        return np.full(len(x), 0.5)

    def predict_proba(self, x):
        return np.column_stack([np.full(len(x), 0.7), np.full(len(x), 0.3)])


@unittest.skipUnless(HAS_TABPFN, "tabpfn is not installed")
class EstimatorConfigTests(unittest.TestCase):
    def run_fake(self, cardinality, task="regression", **kw):
        import tabpfn
        FakeEstimator.instances = []
        rng = np.random.default_rng(0)
        x = np.column_stack([rng.normal(size=(2 * cardinality, 2)), np.arange(2 * cardinality) % cardinality])
        times = np.arange(len(x)) // 4
        y = rng.normal(size=len(x)) if task == "regression" else rng.integers(0, 2, len(x))
        name = "TabPFNRegressor" if task == "regression" else "TabPFNClassifier"
        with mock.patch.object(tabpfn, name, FakeEstimator):
            train_tabpfn(x, y, x[:3], [2], task, train_times=times, **kw)
        return FakeEstimator.instances[0]

    def test_test_rows_are_predicted_in_chunks(self):
        import tabpfn
        from src import tabpfn_model
        sizes = []

        class Recorder(FakeEstimator):
            def predict(self, x):
                sizes.append(len(x))
                return np.arange(len(x), dtype=float)

            def predict_proba(self, x):
                sizes.append(len(x))
                return np.column_stack([np.zeros(len(x)), np.full(len(x), 0.25)])

        rng = np.random.default_rng(0)
        x = np.column_stack([rng.normal(size=(20, 2)), np.arange(20) % 5])
        x_test = np.column_stack([rng.normal(size=(7, 2)), np.arange(7) % 5])
        with mock.patch.object(tabpfn_model, "PREDICT_BATCH", 3), \
                mock.patch.object(tabpfn, "TabPFNRegressor", Recorder), \
                mock.patch.object(tabpfn, "TabPFNClassifier", Recorder):
            pred, _ = train_tabpfn(x, rng.normal(size=20), x_test, [2], "regression", train_times=np.arange(20) // 4)
            self.assertEqual(sizes, [3, 3, 1])
            np.testing.assert_allclose(pred, [0, 1, 2, 0, 1, 2, 0])  # chunks stitched in order
            sizes.clear()
            prob, _ = train_tabpfn(x, rng.integers(0, 2, 20), x_test, [2], "classification",
                                   train_times=np.arange(20) // 4)
            self.assertEqual(sizes, [3, 3, 1])
            np.testing.assert_allclose(prob, np.full(7, 0.25))

    def test_version_is_pinned_and_selectable(self):
        self.assertEqual(self.run_fake(5).version.name, "V2_5")  # default stays TabPFN-2.5
        self.assertEqual(self.run_fake(5, version="v3.5").version.name, "V3_5")
        with self.assertRaises(ValueError):
            self.run_fake(5, version="v9")

    def test_v4_goes_through_the_api_runner_without_local_estimators(self):
        import subprocess
        seen = {}

        def fake_run(cmd, check):
            seen["cmd"] = cmd
            data = np.load(cmd[-2])
            seen["task"], seen["n_train"] = str(data["task"]), len(data["x_train"])
            seen["cat_idxs"], seen["random_state"] = list(data["cat_idxs"]), int(data["random_state"])
            np.savez(cmd[-1], prediction=np.full(len(data["x_test"]), 0.4))
            return subprocess.CompletedProcess(cmd, 0)

        FakeEstimator.instances = []
        rng = np.random.default_rng(0)
        x = np.column_stack([rng.normal(size=(20, 2)), np.arange(20) % 5])
        with mock.patch("subprocess.run", fake_run), mock.patch("shutil.which", return_value="uv"):
            pred, model = train_tabpfn(x, rng.integers(0, 2, 20), x[:3], [2], "classification",
                                       train_times=np.arange(20) // 4, version="v4")
        np.testing.assert_allclose(pred, np.full(3, 0.4))
        self.assertEqual(model, {"version": "v4", "api": True})
        self.assertEqual(seen["cmd"][1:4], ["run", "--quiet", "--script"])
        self.assertTrue(seen["cmd"][4].endswith("tabpfn4_api_runner.py"))
        self.assertEqual((seen["task"], seen["n_train"], seen["cat_idxs"]), ("classification", 20, [2]))
        self.assertEqual(seen["random_state"], 42)
        self.assertEqual(FakeEstimator.instances, [])  # no local model built

    def test_v35_keeps_its_own_categorical_default(self):
        est = self.run_fake(87, version="v3.5")
        self.assertEqual(est.kwargs["inference_config"]["MAX_UNIQUE_FOR_CATEGORICAL_FEATURES"], 1_000_000)

    def test_context_cap_follows_the_version(self):
        with mock.patch.dict(tabpfn_model.MAX_CONTEXT_BY_VERSION, {"v3.5": 8}):
            est = self.run_fake(5, version="v3.5")  # 10 rows, periods of 4 -> latest 2 periods
        self.assertEqual(len(est.x), 6)
        self.assertEqual(len(self.run_fake(5).x), 10)

    def test_wide_id_columns_stay_categorical(self):
        est = self.run_fake(87)
        self.assertEqual(est.kwargs["inference_config"]["MAX_UNIQUE_FOR_CATEGORICAL_FEATURES"], 87)
        self.assertEqual(est.kwargs["categorical_features_indices"], [2])
        self.assertEqual(est.version.name, "V2_5")

    def test_threshold_never_below_the_package_default(self):
        est = self.run_fake(5, task="classification")
        self.assertEqual(est.kwargs["inference_config"]["MAX_UNIQUE_FOR_CATEGORICAL_FEATURES"], 30)


def spy_train(calls, prediction):
    def spy(x_train, y_train, x_test, cat_idxs, task="regression", *, train_times, **kw):
        calls.append(dict(x_train=x_train, y_train=y_train, x_test=x_test, cat_idxs=cat_idxs,
                          task=task, train_times=train_times, **kw))
        return np.full(len(x_test), prediction), object()
    return spy


class FitWiringTests(unittest.TestCase):
    def frame(self, module, id_cols, extra, n=8):
        rng = np.random.default_rng(0)
        data = {c: rng.normal(size=n) for c in module.FEATURE_COLS}
        for c in id_cols:
            data[c] = np.arange(n) % 3
        data.update({k: v(n) for k, v in extra.items()})
        return pl.DataFrame(data)

    def test_count_panel_log_space_and_id_columns(self):
        extra = {"count": lambda n: np.arange(n) + 1.0, "period": lambda n: np.arange(n) // 2}
        train = self.frame(bpc_forecast, ["muni_id", "cat_id"], extra)
        test = self.frame(bpc_forecast, ["muni_id", "cat_id"], extra, n=4)
        calls = []
        with mock.patch.object(tabpfn_model, "train_tabpfn", spy_train(calls, np.log1p(4.0))):
            pred, _ = bpc_forecast.fit_tabpfn(train, test, None, None)
        call = calls[0]
        n_feat = len(bpc_forecast.FEATURE_COLS)
        self.assertEqual(call["task"], "regression")
        self.assertEqual(call["cat_idxs"], [n_feat, n_feat + 1])
        np.testing.assert_array_equal(call["x_train"][:, n_feat], train["muni_id"].to_numpy())
        np.testing.assert_array_equal(call["x_train"][:, n_feat + 1], train["cat_id"].to_numpy())
        np.testing.assert_allclose(call["y_train"], np.log1p(train["count"].to_numpy()))
        np.testing.assert_array_equal(call["train_times"], train["period"].to_numpy())
        np.testing.assert_allclose(pred, np.full(4, 4.0))  # expm1 back-transform

    def test_notam_is_binary_classification(self):
        extra = {"active": lambda n: np.arange(n) % 2, "rezervation_date": lambda n: np.arange(n) // 2}
        train = self.frame(notam_forecast, ["zone_id"], extra)
        test = self.frame(notam_forecast, ["zone_id"], extra, n=4)
        calls = []
        with mock.patch.object(tabpfn_model, "train_tabpfn", spy_train(calls, 0.25)):
            pred, _ = notam_forecast.fit_tabpfn(train, test, None)
        call = calls[0]
        self.assertEqual(call["task"], "classification")
        self.assertEqual(call["cat_idxs"], [len(notam_forecast.FEATURE_COLS)])
        np.testing.assert_array_equal(call["y_train"], train["active"].to_numpy())
        np.testing.assert_array_equal(call["train_times"], train["rezervation_date"].to_numpy())
        np.testing.assert_allclose(pred, np.full(4, 0.25))
        self.assertEqual(call["version"], "v2.5")

    def test_version_passes_through_every_panel(self):
        for module, sig in ((bpc_forecast, 2), (ket_forecast, 1), (nvsc_forecast, 2), (notam_forecast, 1)):
            captured = {}
            def fake(*a, **kw):
                captured.update(kw)
                raise StopIteration
            with mock.patch.object(tabpfn_model, "train_tabpfn", fake):
                frame = pl.DataFrame({c: [0.0, 1.0] for c in module.FEATURE_COLS} |
                                     {c: [0, 1] for c in ("muni_id", "cat_id", "label_id", "diag_id", "zone_id")} |
                                     {"count": [1.0, 2.0], "active": [0, 1], "period": [0, 1],
                                      "rezervation_date": [0, 1]})
                with self.assertRaises(StopIteration):
                    module.fit_tabpfn(frame, frame, *([None] * sig), version="v3.5")
            self.assertEqual(captured["version"], "v3.5", module.__name__)
            expected_cap = nvsc_forecast.TABPFN_35_MAX_CONTEXT if module is nvsc_forecast else None
            self.assertEqual(captured.get("max_context"), expected_cap, module.__name__)


@unittest.skipUnless(weights_cached(), "tabpfn or its gated TabPFN-2.5 weights are not available locally")
class TabPFNSmokeTests(unittest.TestCase):
    def test_regression_and_classification(self):
        rng = np.random.default_rng(0)
        x = np.column_stack([rng.normal(size=(60, 3)), rng.integers(0, 3, 60)])
        times = np.repeat(np.arange(12), 5)
        y = x[:, 0] + rng.normal(scale=0.1, size=60)
        try:
            pred, _ = train_tabpfn(x[:50], y[:50], x[50:], [3], "regression", train_times=times[:50])
            proba, _ = train_tabpfn(x[:50], (y[:50] > 0).astype(float), x[50:], [3], "classification",
                                    train_times=times[:50])
        except Exception as exc:  # only download/authentication/gated-repo/licence failures skip
            text = f"{type(exc).__name__} {exc}".lower()
            if isinstance(exc, OSError) or any(
                    word in text for word in ("download", "authenticat", "gated", "licen", "token", "login")):
                self.skipTest(f"TabPFN weights unavailable: {type(exc).__name__}")
            raise
        self.assertEqual(pred.shape, (10,))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())


if __name__ == "__main__":
    unittest.main()
