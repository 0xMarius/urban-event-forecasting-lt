"""TabPFN-2.5 / TabPFN-3.5 (local, tabpfn package) and TabPFN-4 (Prior Labs hosted API)
in-context regression and classification.

TabPFN has no training loop: the training rows are the context of a single
forward pass. No hyperparameter tuning; the package defaults are used, with
these explicit choices:

- model version pinned explicitly through create_default_for_version (version
  "v2.5" = the "TabPFN" method, "v3.5" = the "TabPFN-3.5" method), whatever the
  installed package's default is (tabpfn 10.5.0 defaults to v3.5). Both weight
  sets are gated: accept each version's licence (ux.priorlabs.ai, Hugging Face)
  and authenticate once before the first run.
- version "v4" (the "TabPFN-4" method) has no open weights yet: it runs on Prior Labs'
  hosted API through scripts/tabpfn4_api_runner.py in its own uv environment (tabpfn-client
  pins scikit-learn<=1.9.0, below the project's). The context and test rows are uploaded;
  the panels are public open-government data. The hosted model can change over time, so
  record the run date when reporting it.
- the integer ID columns are passed as categorical_features_indices. tabpfn only
  keeps a declared categorical column categorical when it has at most
  MAX_UNIQUE_FOR_CATEGORICAL_FEATURES unique values (default 30), so the threshold
  is raised through inference_config to the largest ID cardinality in the context
  (never below the default); otherwise wide IDs (zone, label, municipality,
  diagnosis) would silently be treated as numeric;
- random_state = seeding.offset_seed(42); device CUDA when available;
- context capped at the version's officially supported sample count
  (MAX_CONTEXT_BY_VERSION; TabPFN-2.5: 50,000 rows, TabPFN-3.5: 1,000,000): the most
  recent complete periods that fit are kept, see select_context;
- regression predicts the mean in the caller's target space (log1p for
  counts); classification returns P(class 1).

There is no validation split or early stopping, so no model selection touches
test features.
"""
from pathlib import Path

import numpy as np
import torch

try:
    from .seeding import offset_seed
except ImportError:  # direct execution from src/
    from seeding import offset_seed

MAX_CONTEXT = 50_000  # TabPFN-2.5
# Officially supported training rows per version (tabpfn raises above it); v3.5's value is
# the MAX_NUMBER_OF_SAMPLES stored in its checkpoint's inference config (1,000,000).
MAX_CONTEXT_BY_VERSION = {"v2.5": MAX_CONTEXT, "v3.5": 1_000_000, "v4": 10_000_000}
# Test rows are predicted in chunks of this many rows: one call over NVSC's ~212k test rows ran
# a 24 GB GPU out of memory. Test rows attend only to the context, never to each other, so
# chunking does not change the predictions.
PREDICT_BATCH = 20_000
API_VERSIONS = {"v4"}  # run through the hosted API, not local weights
API_RUNNER = Path(__file__).resolve().parent.parent / "scripts" / "tabpfn4_api_runner.py"
# Package default of MAX_UNIQUE_FOR_CATEGORICAL_FEATURES per version (v3.5: from its checkpoint);
# the override below only ever raises it.
CATEGORICAL_DEFAULT_BY_VERSION = {"v2.5": 30, "v3.5": 1_000_000}
VERSIONS = tuple(MAX_CONTEXT_BY_VERSION)
SEED = 42


def _checkpoint_names(version):
    from tabpfn.model_loading import ModelSource
    if version == "v2.5":
        return [ModelSource.get_classifier_v2_5().default_filename,
                ModelSource.get_regressor_v2_5().default_filename]
    if version == "v3.5":  # one checkpoint holds both heads
        return [ModelSource.get_v3_5().default_filename]
    raise ValueError(f"unsupported TabPFN version {version!r}; expected one of {VERSIONS}")


def api_token_cached():
    """True when a Prior Labs API key is available (TABPFN_TOKEN or the tabpfn token cache)."""
    import os
    if os.environ.get("TABPFN_TOKEN", "").strip():
        return True
    for path in (Path.home() / ".cache" / "tabpfn" / "auth_token", Path.home() / ".tabpfn" / "token"):
        if path.is_file() and path.read_text().strip():
            return True
    return False


def _train_via_api(x_context, y_context, x_test, cat_idxs, task, version):
    """Run the hosted model through the isolated runner script; returns the prediction array."""
    import shutil
    import subprocess
    import tempfile
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is needed to run the TabPFN API runner in its own environment")
    with tempfile.TemporaryDirectory() as tmp:
        in_path, out_path = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(in_path, x_train=x_context, y_train=np.asarray(y_context, dtype=np.float64),
                 x_test=x_test, cat_idxs=np.asarray(list(cat_idxs), dtype=np.int64),
                 task=np.array(task), random_state=np.array(offset_seed(SEED)))
        subprocess.run([uv, "run", "--quiet", "--script", str(API_RUNNER), str(in_path), str(out_path)],
                       check=True)
        prediction = np.load(out_path)["prediction"]
    if len(prediction) != len(x_test):
        raise RuntimeError(f"TabPFN {version} API returned {len(prediction)} predictions for {len(x_test)} rows")
    return np.asarray(prediction, dtype=np.float64)


def weights_cached(version="v2.5"):
    """True when tabpfn is importable and the version's checkpoints are already downloaded.

    Loading without them would start an interactive browser/licence login, so nothing
    that probes availability ever attempts it.
    """
    try:
        from tabpfn.model_loading import prepend_cache_path
    except ImportError:
        return False
    return all(Path(prepend_cache_path(name)).exists() for name in _checkpoint_names(version))


def select_context(train_times, max_context=MAX_CONTEXT):
    """Row indices (ascending) of the most recent complete periods within max_context rows.

    Returns every row when the training set already fits.
    """
    times = np.asarray(train_times)
    if times.ndim != 1:
        raise ValueError("Expected 1D training times")
    if len(times) <= max_context:
        return np.arange(len(times))
    periods, inverse, counts = np.unique(times, return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts[::-1])  # rows when keeping the latest 1, 2, ... periods
    n_kept = int(np.searchsorted(cumulative, max_context, side="right"))
    if n_kept == 0:
        raise ValueError(f"The latest period alone has {counts[-1]} rows, more than max_context={max_context}")
    keep = inverse >= len(periods) - n_kept
    indices = np.flatnonzero(keep)
    return indices


def train_tabpfn(x_train, y_train, x_test, cat_idxs, task="regression", *, train_times,
                 max_context=None, version="v2.5"):
    """Fit TabPFN (version "v2.5" or "v3.5") on the most recent periods and predict test rows.

    cat_idxs are the column positions of the integer ID features. Returns
    (prediction, model); prediction is in the target space of y_train, or
    P(class 1) for task="classification".
    """
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'")
    if version not in MAX_CONTEXT_BY_VERSION:
        raise ValueError(f"unsupported TabPFN version {version!r}; expected one of {VERSIONS}")
    if max_context is None:
        max_context = MAX_CONTEXT_BY_VERSION[version]
    from tabpfn import TabPFNClassifier, TabPFNRegressor  # lazy: optional dependency
    from tabpfn.constants import ModelVersion

    from tabpfn.inference_config import InferenceConfig

    rows = select_context(train_times, max_context)
    times = np.asarray(train_times)
    print(f"TabPFN {version} context: {len(rows)} of {len(times)} rows, "
          f"{len(np.unique(times[rows]))} of {len(np.unique(times))} periods", flush=True)
    x_context = np.asarray(x_train, dtype=np.float32)[rows]
    y_context = np.asarray(y_train)[rows]
    if version in API_VERSIONS:
        if task == "classification":
            y_context = y_context.astype(int)
        prediction = _train_via_api(x_context, y_context, np.asarray(x_test, dtype=np.float32),
                                    cat_idxs, task, version)
        return prediction, {"version": version, "api": True}
    cardinality = max((len(np.unique(x_context[:, i])) for i in cat_idxs), default=0)
    default_categorical = (InferenceConfig.__dataclass_fields__["MAX_UNIQUE_FOR_CATEGORICAL_FEATURES"].default
                           if version == "v2.5" else CATEGORICAL_DEFAULT_BY_VERSION[version])
    max_categorical = max(cardinality, default_categorical)
    estimator_cls = TabPFNRegressor if task == "regression" else TabPFNClassifier
    model = estimator_cls.create_default_for_version(
        ModelVersion(version),
        categorical_features_indices=list(cat_idxs),
        inference_config={"MAX_UNIQUE_FOR_CATEGORICAL_FEATURES": max_categorical},
        random_state=offset_seed(SEED),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    if task == "classification":
        y_context = y_context.astype(int)
    model.fit(x_context, y_context)
    x_test = np.asarray(x_test, dtype=np.float32)
    chunks = [x_test[i:i + PREDICT_BATCH] for i in range(0, len(x_test), PREDICT_BATCH)] or [x_test]
    if task == "regression":
        return np.concatenate([np.asarray(model.predict(c), dtype=np.float64) for c in chunks]), model
    proba = np.concatenate([model.predict_proba(c) for c in chunks])
    classes = list(model.classes_)
    if 1 not in classes:  # a context with only class 0
        return np.zeros(len(x_test)), model
    return np.asarray(proba[:, classes.index(1)], dtype=np.float64), model
