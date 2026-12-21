"""Shared FT-Transformer training using the authors' rtdl-revisiting-models package.

Numerical affine tokens, categorical embeddings and a CLS prediction token use
the official architecture, including its modified pre-normalization and ReGLU.
Validation keeps the final 10% of complete training periods; feature scaling
uses fitting rows only. Test features are accessed only after model selection.
"""
import copy

import numpy as np
import torch
from rtdl_revisiting_models import FTTransformer
from sklearn.metrics import roc_auc_score
from torch import nn

try:
    from .seeding import offset_seed
except ImportError:  # direct execution from src/
    from seeding import offset_seed

MAX_EPOCHS = 300
PATIENCE = 30
BATCH_SIZE = 256
PREDICT_BATCH_SIZE = 1024
VAL_FRACTION = 0.1


def train_val_split(times, val_fraction=VAL_FRACTION):
    """Keep complete trailing periods together, even in series-grouped panels."""
    times = np.asarray(times)
    if times.ndim != 1 or not 0 < val_fraction < 1:
        raise ValueError("Expected 1D training times and 0 < val_fraction < 1")
    if np.asarray(times != times).any() or any(value is None for value in times):
        raise ValueError("Training times must not contain missing values")
    periods = np.unique(times)
    if len(periods) < 2:
        raise ValueError("FT-Transformer needs at least two training time periods")
    boundary = periods[-max(1, int(len(periods) * val_fraction))]
    return np.flatnonzero(times < boundary), np.flatnonzero(times >= boundary)


class FittedFTTransformer:
    """Network plus fitted preprocessing; predict returns targets or P(active=1)."""

    def __init__(self, network, mean, scale, cat_dims, task):
        self.network = network
        self.device = next(network.parameters()).device
        self.mean_ = mean
        self.scale_ = scale
        self.cat_dims = tuple(cat_dims)
        self.task = task
        self.history_ = []
        self.best_epoch_ = None
        self.best_validation_score_ = None
        self.validation_metric_ = None

    def _features(self, x_cont, x_cat):
        x_cont = np.asarray(x_cont, dtype=np.float32)
        x_cat = np.asarray(x_cat)
        if x_cont.ndim != 2 or x_cont.shape[1] != len(self.mean_):
            raise ValueError("Unexpected continuous feature shape")
        if x_cat.shape != (len(x_cont), len(self.cat_dims)):
            raise ValueError("Unexpected categorical feature shape")
        if not np.isfinite(x_cont).all() or not np.isfinite(x_cat).all():
            raise ValueError("Features must be finite")
        for column, cardinality in zip(x_cat.T, self.cat_dims):
            if np.any(column != np.floor(column)) or np.any(column < 0) or np.any(column >= cardinality):
                raise ValueError("Categorical IDs must be integers within their cardinality")
        normalized = (x_cont - self.mean_) / self.scale_
        if not np.isfinite(normalized).all():
            raise ValueError("Standardized features must be finite")
        return torch.from_numpy(normalized), torch.from_numpy(x_cat.astype(np.int64))

    @torch.no_grad()
    def _predict_tensors(self, x_cont, x_cat):
        self.network.eval()
        predictions = []
        for start in range(0, len(x_cont), PREDICT_BATCH_SIZE):
            output = self.network(
                x_cont[start:start + PREDICT_BATCH_SIZE] if x_cont.shape[1] else None,
                x_cat[start:start + PREDICT_BATCH_SIZE] if self.cat_dims else None,
            ).reshape(-1)
            predictions.append(output.cpu())
        logits = torch.cat(predictions) if predictions else torch.empty(0)
        if self.task == "classification":
            logits = logits.sigmoid()
        return logits.numpy()

    def predict(self, x_cont, x_cat):
        cont, cat = self._features(x_cont, x_cat)
        prediction = self._predict_tensors(cont.to(self.device), cat.to(self.device))
        if not np.isfinite(prediction).all():
            raise FloatingPointError("FT-Transformer produced nonfinite predictions")
        return prediction


def validation_score(task, use_auc, y_val, prediction):
    """ROC AUC, clipped binary cross-entropy or RMSE of validation predictions."""
    if use_auc:
        return float(roc_auc_score(y_val, prediction))
    if task == "classification":
        probability = np.clip(prediction.astype(np.float64), 1e-7, 1 - 1e-7)
        return float(-np.mean(y_val * np.log(probability)
                              + (1 - y_val) * np.log1p(-probability)))
    return float(np.sqrt(np.mean((prediction.astype(np.float64) - y_val) ** 2)))


def fit_with_early_stopping(model, optimizer, batch_order, batch_loss, val_inputs, y_val, *,
                            name, max_epochs, patience, batch_size, verbose):
    """Train model.network in place and restore the best validation epoch.

    batch_order() returns this epoch's shuffled fitting rows; batch_loss(indices)
    returns the training loss of one batch. Validation predictions come from
    model._predict_tensors(*val_inputs): ROC AUC for binary labels when both
    classes occur in validation, otherwise BCE (classification) or RMSE.
    """
    network = model.network
    use_auc = model.task == "classification" and len(np.unique(y_val)) == 2
    model.validation_metric_ = ("auc" if use_auc else
                                "bce" if model.task == "classification" else "rmse")
    best_score = -np.inf if use_auc else np.inf
    best_state = None
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        network.train()
        order = batch_order()
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = torch.as_tensor(order[start:start + batch_size], device=model.device)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(indices)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {name} training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        prediction = model._predict_tensors(*val_inputs)
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"Nonfinite {name} validation predictions")
        score = validation_score(model.task, use_auc, y_val, prediction)
        model.history_.append({"epoch": epoch, "loss": loss_sum / len(order),
                               "validation_score": score})
        improved = score > best_score if use_auc else score < best_score
        if improved:
            best_score = score
            best_state = copy.deepcopy(network.state_dict())
            model.best_epoch_ = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if verbose and (epoch == 1 or epoch % verbose == 0):
            print(f"{name} epoch {epoch}: loss={loss_sum / len(order):.5f}, "
                  f"validation {model.validation_metric_}={score:.5f}", flush=True)
        if stale_epochs >= patience:
            break
    network.load_state_dict(best_state)
    model.best_validation_score_ = best_score
    if verbose:
        print(f"{name}: restored epoch {model.best_epoch_} "
              f"({model.validation_metric_}={best_score:.5f})", flush=True)


def train_ft_transformer(x_train_cont, y_train, x_test_cont, x_train_cat,
                         x_test_cat, cat_dims, task="regression", seed=42, *,
                         train_times, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                         batch_size=BATCH_SIZE, model_kwargs=None, verbose=25):
    """Return (1D test predictions, fitted model) for log counts or binary labels.

    Pass raw continuous columns and integer categorical IDs separately. Scaling
    is fitted internally on periods preceding validation. Regression fits the
    caller's target space; classification trains BCE and returns probabilities.
    Optional model_kwargs override the official three-block default architecture.
    """
    if task not in {"regression", "classification"}:
        raise ValueError(f"Unsupported FT-Transformer task: {task}")
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("Epochs, patience and batch size must be positive")
    if any(not isinstance(c, (int, np.integer)) or c < 1 for c in cat_dims):
        raise ValueError("Categorical cardinalities must be positive integers")
    x_cont = np.asarray(x_train_cont, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float32)
    if x_cont.ndim != 2 or y.shape != (len(x_cont),) or len(train_times) != len(x_cont):
        raise ValueError("Training features, 1D targets and times must have matching lengths")
    if not np.isfinite(x_cont).all() or not np.isfinite(y).all():
        raise ValueError("Training features and targets must be finite")
    fit_idx, val_idx = train_val_split(train_times)
    if task == "classification":
        if not np.isin(y, [0, 1]).all() or not np.array_equal(np.unique(y[fit_idx]), [0, 1]):
            raise ValueError("Binary FT-Transformer fitting requires both labels 0 and 1")

    mean = x_cont[fit_idx].mean(axis=0)
    scale = x_cont[fit_idx].std(axis=0)
    scale[scale == 0] = 1.0
    kwargs = FTTransformer.get_default_kwargs()
    if model_kwargs:
        kwargs.update(model_kwargs)
    torch.manual_seed(offset_seed(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = FTTransformer(n_cont_features=x_cont.shape[1],
                            cat_cardinalities=list(cat_dims), d_out=1, **kwargs)
    network.to(device)
    model = FittedFTTransformer(network, mean, scale, cat_dims, task)
    cont, cat = model._features(x_cont, x_train_cat)
    cont, cat = cont.to(device), cat.to(device)
    targets = torch.from_numpy(y).to(device)
    optimizer = torch.optim.AdamW(network.make_parameter_groups(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
    generator = torch.Generator().manual_seed(offset_seed(seed))

    def batch_order():
        return fit_idx[torch.randperm(len(fit_idx), generator=generator).numpy()]

    def batch_loss(indices):
        output = network(cont[indices] if cont.shape[1] else None,
                         cat[indices] if cat_dims else None).reshape(-1)
        return criterion(output, targets[indices])

    val_index = torch.as_tensor(val_idx, device=device)
    fit_with_early_stopping(model, optimizer, batch_order, batch_loss,
                            (cont[val_index], cat[val_index]), y[val_idx],
                            name="FT-Transformer", max_epochs=max_epochs, patience=patience,
                            batch_size=batch_size, verbose=verbose)
    return model.predict(x_test_cont, x_test_cat), model
