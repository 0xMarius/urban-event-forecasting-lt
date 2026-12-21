"""
TabNet wrapper: shared helper for the GBDT-vs-deep-learning ablation.
==============================================================================
Adds TabNet (Arik & Pfister 2019, via the `pytorch-tabnet` package) as a
fourth model alongside XGBoost, the from-scratch embedding MLP, and the
regularized MLP in bpc_forecast.py/ket_forecast.py/notam_forecast.py/
nvsc_forecast.py. docs/notes/lit-notes.md repeatedly flags TabNet as an unreliable
deep-learning baseline for tabular data ("beaten by XGBoost, slow, overfits
small data, worst F1 on 19/28 datasets in one benchmark") - this module lets
each forecast script test that claim directly against its own panel rather
than taking it on faith.

TabNet handles categorical features internally via its own learned
embeddings (cat_idxs/cat_dims/cat_emb_dim), so categorical id columns
(muni_id, cat_id, zone_id, label_id, diag_id) are passed in raw - as the
trailing columns of the feature matrix, not one-hot or externally embedded -
alongside the standardized continuous feature columns, mirroring how each
script's embedding MLP keeps a separate embedding table per categorical axis.

Early stopping uses the latest VAL_FRACTION of unique training time periods,
keeping every municipality/category/zone in a period together. Explicit
train_times are required because panel rows can be grouped by series rather
than sorted by date. The held-out test set is used only for final prediction.
"""

import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor

try:
    from .seeding import offset_seed
except ImportError:  # direct execution from src/
    from seeding import offset_seed

MAX_EPOCHS = 300
PATIENCE = 30
BATCH_SIZE = 2048
VAL_FRACTION = 0.1  # carved from train only, for early stopping - never touches test

# Keys accepted in train_tabnet's `params` dict. Everything else is rejected so a
# typo in a tuning grid fails loudly instead of silently running the defaults.
ALLOWED_PARAMS = {"n_d", "n_a", "n_steps", "gamma", "lambda_sparse", "lr", "max_epochs"}


def train_val_split(times, val_fraction=VAL_FRACTION):
    """Keep complete trailing time periods for validation, regardless of row order."""
    times = np.asarray(times)
    if times.ndim != 1 or not 0 < val_fraction < 1:
        raise ValueError("Expected 1D training times and 0 < val_fraction < 1")
    periods = np.unique(times)
    if len(periods) < 2:
        raise ValueError("TabNet needs at least two training time periods")
    n_val = max(1, int(len(periods) * val_fraction))
    boundary = periods[-n_val]
    return np.flatnonzero(times < boundary), np.flatnonzero(times >= boundary)


def train_tabnet(x_train, y_train, x_test, cat_idxs, cat_dims, cat_emb_dim, task="regression",
                 seed=42, *, train_times, params=None):
    """
    x_train/x_test: float32 arrays with standardized continuous columns
    first, raw-integer categorical id columns last - cat_idxs are the
    positions of those id columns within the array, cat_dims their
    cardinalities (len(muni_ids) etc.), cat_emb_dim the embedding width to
    use per categorical column (list, same order as cat_idxs).
    train_times: one date/period per training row, used to keep validation chronological.
    y_train: target in whatever space the caller wants TabNet to fit -
    log1p(count) for regression (caller expm1()s the prediction back),
    0/1 for classification.
    params: optional hyperparameter overrides for the tuning harness, allowed
    keys = ALLOWED_PARAMS. n_d and n_a default to each other when only one is
    given; lr is passed as optimizer_params=dict(lr=lr); max_epochs overrides
    MAX_EPOCHS for this fit only. params=None reproduces the previous defaults
    exactly (pytorch-tabnet defaults n_d=n_a=8, n_steps=3, gamma=1.3,
    lambda_sparse=1e-3, Adam lr=2e-2).
    Returns (prediction, model); model.best_cost is the validation metric at
    the best epoch (rmse for regression, auc/accuracy for classification).
    Regression predictions are 1D; classification predictions are P(class=1)
    from predict_proba.
    """
    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported TabNet task: {task}")
    if len(train_times) != len(x_train) or len(y_train) != len(x_train):
        raise ValueError("Training features, targets and times must have matching lengths")

    params = dict(params or {})
    unknown = set(params) - ALLOWED_PARAMS
    if unknown:
        raise ValueError(f"Unsupported TabNet params: {sorted(unknown)}")
    if "n_d" in params and "n_a" not in params:
        params["n_a"] = params["n_d"]
    elif "n_a" in params and "n_d" not in params:
        params["n_d"] = params["n_a"]
    max_epochs = int(params.pop("max_epochs", MAX_EPOCHS))
    model_kwargs = {k: params[k] for k in ("n_d", "n_a", "n_steps", "gamma", "lambda_sparse")
                    if k in params}
    if "lr" in params:
        model_kwargs["optimizer_params"] = dict(lr=params["lr"])

    train_idx, val_idx = train_val_split(train_times)
    if len(train_idx) < 2:
        raise ValueError("TabNet needs at least two fit rows for batch normalization")

    model_cls = TabNetClassifier if task == "classification" else TabNetRegressor
    model = model_cls(cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=cat_emb_dim, seed=offset_seed(seed),
                      verbose=25, **model_kwargs)

    if task == "classification":
        y_fit = y_train.astype(np.int64)
        if not np.array_equal(np.unique(y_fit[train_idx]), [0, 1]):
            raise ValueError("Binary TabNet training requires both labels 0 and 1")
        # AUC is undefined on a validation period containing only one class.
        eval_metric = ["auc"] if len(np.unique(y_fit[val_idx])) == 2 else ["accuracy"]
    else:
        y_fit = y_train.reshape(-1, 1).astype(np.float32)
        eval_metric = ["rmse"]

    # pytorch-tabnet's DataLoader defaults to drop_last=True: if batch_size exceeds the
    # number of fit-rows (e.g. KET's ~1.6k-row training split, after carving out the
    # validation slice), that silently drops every batch - zero gradient steps, an
    # untrained model, and garbage predictions, with no error raised. Cap batch_size (and
    # the matching virtual_batch_size for ghost batch norm) to the actual row count on
    # small panels instead of always using the fixed BATCH_SIZE meant for the big ones.
    n_fit = len(train_idx)
    batch_size = min(BATCH_SIZE, n_fit)
    # BatchNorm cannot train on a final singleton batch. Adjust the batch size
    # instead of discarding rows (including the small-panel case).
    while n_fit % batch_size == 1:
        batch_size -= 1
    virtual_batch_size = min(128, batch_size)

    model.fit(
        X_train=x_train[train_idx], y_train=y_fit[train_idx],
        eval_set=[(x_train[val_idx], y_fit[val_idx])], eval_name=["validation"], eval_metric=eval_metric,
        max_epochs=max_epochs, patience=PATIENCE,
        batch_size=batch_size, virtual_batch_size=virtual_batch_size, drop_last=False,
    )

    if task == "classification":
        prediction = model.predict_proba(x_test)[:, 1]
    else:
        prediction = model.predict(x_test).ravel()
    return prediction, model
