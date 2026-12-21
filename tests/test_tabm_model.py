import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import torch

HAVE_PACKAGES = all(importlib.util.find_spec(name) is not None
                    for name in ["tabm", "rtdl_num_embeddings"])
if HAVE_PACKAGES:
    from src import ft_transformer_model as ft
    from src import tabm_model

ARCHS = ["tabm", "mlp-plr"]
TASKS = ["regression", "classification"]


@unittest.skipUnless(HAVE_PACKAGES, "tabm / rtdl_num_embeddings not installed")
class TabMTrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def arrays(self):
        rng = np.random.default_rng(42)
        cont = rng.normal(size=(19, 3)).astype(np.float32)
        cont[:, 2] = np.arange(19) % 2  # binary feature: a single PLE bin
        cat = np.column_stack([np.arange(19) % 2, np.arange(19) % 3])
        times = np.array([0] * 9 + [1] * 8 + [2] * 2)
        y = (np.arange(19) % 2).astype(float)
        return cont, cat, times, y

    def train(self, arch, task="regression", test_cont=None, **kwargs):
        cont, cat, times, y = self.arrays()
        test_cont = cont[:4] if test_cont is None else test_cont
        return tabm_model.train_tabm(cont, y, test_cont, cat, cat[:4], [2, 3],
            task=task, train_times=times, arch=arch, max_epochs=2, batch_size=8,
            verbose=0, **kwargs)

    def test_reuses_ft_transformer_split_and_constants(self):
        self.assertIs(tabm_model.train_val_split, ft.train_val_split)
        self.assertIs(tabm_model.fit_with_early_stopping, ft.fit_with_early_stopping)
        self.assertEqual((tabm_model.MAX_EPOCHS, tabm_model.PATIENCE, tabm_model.BATCH_SIZE),
                         (ft.MAX_EPOCHS, ft.PATIENCE, ft.BATCH_SIZE))

    def test_both_archs_and_tasks_shapes_values_and_reproducibility(self):
        for arch in ARCHS:
            for task in TASKS:
                with self.subTest(arch=arch, task=task):
                    pred, model = self.train(arch, task)
                    self.assertEqual(pred.shape, (4,))
                    self.assertTrue(np.isfinite(pred).all())
                    self.assertEqual(len(model.history_), 2)
                    self.assertIn(model.best_epoch_, [1, 2])
                    self.assertEqual(model.k, 32 if arch == "tabm" else 1)
                    if task == "classification":
                        self.assertTrue(((pred >= 0) & (pred <= 1)).all())
                        self.assertEqual(model.validation_metric_, "auc")
                    cont, cat, _, _ = self.arrays()
                    np.testing.assert_allclose(pred, model.predict(cont[:4], cat[:4]))
                    repeated, _ = self.train(arch, task)
                    np.testing.assert_array_equal(pred, repeated)
                    other_seed, _ = self.train(arch, task, seed=7)
                    self.assertFalse(np.array_equal(pred, other_seed))

    def test_prediction_is_mean_of_member_outputs(self):
        cont, cat, _, _ = self.arrays()
        for task in TASKS:
            with self.subTest(task=task):
                _, model = self.train("tabm", task)
                x_cont, x_cat = model._features(cont[:4], cat[:4])
                model.network.eval()
                with torch.no_grad():
                    members = model.network(x_cont.to(model.device),
                                            x_cat.to(model.device))[..., 0].cpu()
                self.assertEqual(tuple(members.shape), (4, 32))
                if task == "classification":
                    members = members.sigmoid()
                np.testing.assert_allclose(model.predict(cont[:4], cat[:4]),
                                           members.mean(1).numpy(), rtol=1e-5, atol=1e-6)

    def test_validation_rows_are_final_periods_and_preprocessing_uses_fitting_rows(self):
        cont, cat, times, y = self.arrays()
        cont[-2:, :2] = 1e5  # validation period only
        for arch in ARCHS:
            with self.subTest(arch=arch):
                seen = []
                original = tabm_model.FittedTabM._predict_tensors
                def capture(model, x_cont, x_cat):
                    seen.append((x_cont.clone(), x_cat.clone()))
                    return original(model, x_cont, x_cat)
                with patch.object(tabm_model.FittedTabM, "_predict_tensors", capture):
                    _, model = tabm_model.train_tabm(cont, y, cont[:2], cat, cat[:2], [2, 3],
                        train_times=times, arch=arch, max_epochs=2, batch_size=8, verbose=0)
                np.testing.assert_allclose(model.mean_, cont[:17].mean(0))
                np.testing.assert_allclose(model.scale_, cont[:17].std(0))
                expected_cont, expected_cat = model._features(cont[-2:], cat[-2:])
                for x_cont, x_cat in seen[:-1]:  # last call predicts the test rows
                    torch.testing.assert_close(x_cont.cpu(), expected_cont)
                    torch.testing.assert_close(x_cat.cpu(), expected_cat)
                if arch == "tabm":
                    standardized = (cont[:17] - model.mean_) / model.scale_
                    for column, edges in enumerate(model.bins_):
                        self.assertAlmostEqual(edges.max().item(), standardized[:, column].max(), places=5)
                        self.assertAlmostEqual(edges.min().item(), standardized[:, column].min(), places=5)
                    self.assertEqual(len(model.bins_[2]), 2)

    def test_test_features_never_influence_fitting(self):
        cont, _, _, _ = self.arrays()
        perturbed = cont[:4].copy()
        perturbed[[1, 3]] = [1e4, -1e4, 0.0]
        for arch in ARCHS:
            for task in TASKS:
                with self.subTest(arch=arch, task=task):
                    pred, _ = self.train(arch, task)
                    changed, _ = self.train(arch, task, test_cont=perturbed)
                    np.testing.assert_array_equal(pred[[0, 2]], changed[[0, 2]])

    def test_constant_columns_and_single_feature_types(self):
        cont, cat, times, y = self.arrays()
        cont[:, 0] = 3.0
        empty_cat = np.empty((19, 0), dtype=np.int64)
        empty_cont = np.empty((19, 0), dtype=np.float32)
        for arch in ARCHS:
            with self.subTest(arch=arch):
                pred, _ = tabm_model.train_tabm(cont, y, cont[:2], cat, cat[:2], [2, 3],
                    train_times=times, arch=arch, max_epochs=1, verbose=0)
                self.assertTrue(np.isfinite(pred).all())
                pred, _ = tabm_model.train_tabm(cont, y, cont[:2], empty_cat, empty_cat[:2], [],
                    train_times=times, arch=arch, max_epochs=1, verbose=0)
                self.assertEqual(pred.shape, (2,))
                pred, _ = tabm_model.train_tabm(empty_cont, y, empty_cont[:2], cat, cat[:2], [2, 3],
                    train_times=times, arch=arch, max_epochs=1, verbose=0)
                self.assertEqual(pred.shape, (2,))

    def test_one_class_validation_uses_bce_and_stops_early(self):
        cont, cat, times, y = self.arrays()
        y[-2:] = 0
        with patch.object(tabm_model.FittedTabM, "_predict_tensors",
                          return_value=np.array([0.5, 0.5], dtype=np.float32)):
            _, model = tabm_model.train_tabm(cont, y, cont[:2], cat, cat[:2], [2, 3],
                task="classification", train_times=times, max_epochs=8, patience=1, verbose=0)
        self.assertEqual(model.validation_metric_, "bce")
        self.assertEqual(len(model.history_), 2)
        self.assertEqual(model.best_epoch_, 1)

    def test_invalid_inputs(self):
        cont, cat, times, y = self.arrays()
        cases = [
            dict(y=np.zeros(19), task="classification"),
            dict(y=np.full(19, 0.5), task="classification"),
            dict(y=np.full(19, np.nan)),
            dict(cat=cat + 3),
            dict(cat=cat + 0.5),
            dict(task="ranking"),
            dict(arch="resnet"),
            dict(max_epochs=0),
            dict(cat_dims=[2, 0]),
            dict(train_times=times[:-1]),
        ]
        for case in cases:
            args = dict(y=y, cat=cat, task="regression", arch="tabm", max_epochs=1,
                        cat_dims=[2, 3], train_times=times) | case
            with self.subTest(case=list(case)), self.assertRaises(ValueError):
                tabm_model.train_tabm(cont, args["y"], cont[:2], args["cat"], cat[:2],
                    args["cat_dims"], task=args["task"], train_times=args["train_times"],
                    arch=args["arch"], max_epochs=args["max_epochs"], verbose=0)


if __name__ == "__main__":
    unittest.main()
