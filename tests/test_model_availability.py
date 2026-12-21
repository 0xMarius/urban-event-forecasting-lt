import unittest
from unittest import mock

import horizon_experiment
import main
from src import model_availability as av
from src.model_availability import select_models

NAMES = main.MODEL_NAMES


def fake_reason(missing):
    return lambda name: f"{name} is missing" if name in missing else None


class SelectModelsTests(unittest.TestCase):
    def test_default_run_skips_unavailable_with_one_warning_each(self):
        with mock.patch.object(av, "missing_reason", fake_reason({"TabPFN", "CatBoost"})), \
                mock.patch("builtins.print") as out:
            chosen = select_models(None, NAMES)
        self.assertEqual(chosen, [n for n in NAMES if n not in ("TabPFN", "CatBoost")])
        self.assertEqual(out.call_count, 2)

    def test_default_run_with_everything_available_is_unrestricted(self):
        with mock.patch.object(av, "missing_reason", fake_reason(set())):
            self.assertIsNone(select_models(None, NAMES))

    def test_explicit_request_for_unavailable_model_stops(self):
        with mock.patch.object(av, "missing_reason", fake_reason({"TabPFN"})):
            with self.assertRaises(SystemExit) as ctx:
                select_models(["XGBoost", "TabPFN"], NAMES)
            self.assertIn("TabPFN", str(ctx.exception))
            self.assertEqual(select_models(["XGBoost", "CatBoost"], NAMES), ["XGBoost", "CatBoost"])

    def test_original_five_are_never_checked(self):
        for name in main.BASE_MODEL_NAMES:
            self.assertIsNone(av.missing_reason(name))

    def test_tabpfn_needs_weights_and_cuda_without_triggering_a_download(self):
        with mock.patch.object(av.importlib.util, "find_spec", return_value=object()), \
                mock.patch("src.tabpfn_model.weights_cached", return_value=False):
            self.assertIn("weights", av.missing_reason("TabPFN"))
        with mock.patch.object(av.importlib.util, "find_spec", return_value=object()), \
                mock.patch("src.tabpfn_model.weights_cached", return_value=True), \
                mock.patch("torch.cuda.is_available", return_value=False):
            self.assertIn("CUDA", av.missing_reason("TabPFN"))
        with mock.patch.object(av.importlib.util, "find_spec", return_value=None):
            self.assertIn("not installed", av.missing_reason("CatBoost"))

    def test_tabpfn4_needs_only_uv_and_an_api_key(self):
        with mock.patch("shutil.which", return_value="uv"), \
                mock.patch("src.tabpfn_model.api_token_cached", return_value=True), \
                mock.patch("torch.cuda.is_available", return_value=False):
            self.assertIsNone(av.missing_reason("TabPFN-4"))
        with mock.patch("shutil.which", return_value="uv"), \
                mock.patch("src.tabpfn_model.api_token_cached", return_value=False):
            self.assertIn("API key", av.missing_reason("TabPFN-4"))

    def test_each_tabpfn_method_checks_its_own_weights(self):
        def cached(version="v2.5"):
            return version == "v2.5"
        with mock.patch.object(av.importlib.util, "find_spec", return_value=object()), \
                mock.patch("src.tabpfn_model.weights_cached", cached), \
                mock.patch("torch.cuda.is_available", return_value=True):
            self.assertIsNone(av.missing_reason("TabPFN"))
            self.assertIn("TabPFN-3.5 weights", av.missing_reason("TabPFN-3.5"))


class EntryPointTests(unittest.TestCase):
    def run_horizon(self, argv, missing):
        seen = []
        with mock.patch("sys.argv", ["horizon_experiment.py", *argv]), \
                mock.patch.object(av, "missing_reason", fake_reason(missing)), \
                mock.patch.object(horizon_experiment, "run_dataset", lambda k, h, r, models: seen.append(models)), \
                mock.patch.object(horizon_experiment, "plot_dataset", lambda *a: []), \
                mock.patch("builtins.print"):
            horizon_experiment.main()
        return seen

    def test_horizon_default_skips_and_explicit_stops(self):
        seen = self.run_horizon(["--only", "notam"], {"TabPFN"})
        self.assertEqual(seen, [[n for n in NAMES if n != "TabPFN"]])
        with self.assertRaises(SystemExit):
            self.run_horizon(["--only", "notam", "--models", "TabPFN"], {"TabPFN"})

    def test_horizon_fast_keeps_slow_models_out_and_unavailable_out(self):
        seen = self.run_horizon(["--only", "notam", "--fast"], {"CatBoost"})
        self.assertEqual(seen, [["XGBoost", "Embedding MLP", "Regularized MLP"]])

    def test_horizon_all_available_passes_none(self):
        self.assertEqual(self.run_horizon(["--only", "notam"], set()), [None])


if __name__ == "__main__":
    unittest.main()
