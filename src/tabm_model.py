"""Shared TabM and MLP-PLR training (tabm and rtdl-num-embeddings packages).

Both models follow ft_transformer_model's contract: validation keeps the final
10% of complete training periods, scaling and bin edges use fitting rows only,
early stopping restores the best epoch, and test features are touched only
after model selection. No hyperparameter tuning; defaults are:

- arch="tabm" (TabM paper, Gorishniy et al. 2025, and its example notebook):
  TabM.make defaults (k=32 BatchEnsemble members, 2 blocks of width 512,
  dropout 0.1, ReLU) with PiecewiseLinearEmbeddings(version="B",
  d_embedding=16, activation=False) on 48 quantile bins; categorical IDs
  one-hot encoded. Members share each training batch; the loss is the mean
  of the k members' losses and predictions average the members (probabilities
  for classification).
- arch="mlp-plr" (Gorishniy et al. 2022, rtdl-num-embeddings README): one MLP
  (k=1, 2 blocks of width 256, dropout 0.1, ReLU) on non-lite
  PeriodicEmbeddings (d_embedding=24, 48 frequencies, frequency_init_scale
  0.01, ReLU), with learned 24-dimensional embeddings for categorical IDs.
- Both: AdamW(lr=2e-3, weight_decay=3e-4) and gradient clipping at norm 1.0
  (TabM defaults). Regression trains MSE in the caller's target space;
  classification trains BCE and early-stops on validation ROC AUC.
"""
import contextlib
import warnings

import numpy as np
import torch
from rtdl_num_embeddings import PeriodicEmbeddings, PiecewiseLinearEmbeddings, compute_bins
from rtdl_revisiting_models import CategoricalEmbeddings
from tabm import MLPBackbone, TabM
from torch import nn

try:
    from .ft_transformer_model import (BATCH_SIZE, MAX_EPOCHS, PATIENCE, PREDICT_BATCH_SIZE,
                                       FittedFTTransformer, fit_with_early_stopping,
                                       train_val_split)
    from .seeding import offset_seed
except ImportError:  # direct execution from src/
    from ft_transformer_model import (BATCH_SIZE, MAX_EPOCHS, PATIENCE, PREDICT_BATCH_SIZE,
                                      FittedFTTransformer, fit_with_early_stopping,
                                      train_val_split)
    from seeding import offset_seed

ARCHS = {"tabm": "TabM", "mlp-plr": "MLP-PLR"}
N_BINS = 48
PLE_D_EMBEDDING = 16
PLR_D_EMBEDDING = 24
LR = 2e-3
WEIGHT_DECAY = 3e-4


class MLPPLR(nn.Module):
    """Periodic (PLR) numerical and learned categorical embeddings, then an MLP."""

    def __init__(self, n_cont_features, cat_cardinalities, d_embedding=PLR_D_EMBEDDING,
                 n_blocks=2, d_block=256, dropout=0.1):
        super().__init__()
        self.num_embeddings = (PeriodicEmbeddings(n_cont_features, d_embedding, lite=False)
                               if n_cont_features else None)
        self.cat_embeddings = (CategoricalEmbeddings(list(cat_cardinalities), d_embedding)
                               if cat_cardinalities else None)
        d_in = (n_cont_features + len(cat_cardinalities)) * d_embedding
        self.backbone = MLPBackbone(d_in=d_in, n_blocks=n_blocks, d_block=d_block,
                                    dropout=dropout)
        self.output = nn.Linear(d_block, 1)

    def forward(self, x_cont=None, x_cat=None):
        """Return (batch, k=1, 1) so both architectures share the member axis."""
        parts = []
        if self.num_embeddings is not None:
            parts.append(self.num_embeddings(x_cont).flatten(1))
        if self.cat_embeddings is not None:
            parts.append(self.cat_embeddings(x_cat).flatten(1))
        return self.output(self.backbone(torch.cat(parts, dim=1)))[:, None]


@contextlib.contextmanager
def single_bins_allowed():
    """Binary/low-cardinality features legitimately get a single PLE bin."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"The \d+-th feature has just two bin edges")
        yield


def fitting_bins(x_fit):
    """Quantile bin edges from standardized fitting rows; constant columns get one bin."""
    x_fit = torch.as_tensor(x_fit)
    varying = [j for j in range(x_fit.shape[1]) if (x_fit[:, j] != x_fit[0, j]).any()]
    bins = [torch.tensor([-1.0, 1.0]) + x_fit[0, j] for j in range(x_fit.shape[1])]
    if varying:
        n_bins = min(N_BINS, len(x_fit) - 1)
        with single_bins_allowed():
            edges = compute_bins(x_fit[:, varying], n_bins=n_bins)
        for j, column_edges in zip(varying, edges):
            bins[j] = column_edges
    return bins


def build_network(arch, n_cont_features, cat_dims, bins=None):
    if arch == "mlp-plr":
        return MLPPLR(n_cont_features, list(cat_dims))
    num_embeddings = None
    if n_cont_features:
        with single_bins_allowed():
            num_embeddings = PiecewiseLinearEmbeddings(bins, d_embedding=PLE_D_EMBEDDING,
                                                       activation=False, version="B")
    return TabM.make(n_num_features=n_cont_features, cat_cardinalities=list(cat_dims),
                     d_out=1, num_embeddings=num_embeddings)


class FittedTabM(FittedFTTransformer):
    """Network plus fitted preprocessing; predict averages the k members."""

    def __init__(self, network, mean, scale, cat_dims, task, arch, bins=None):
        super().__init__(network, mean, scale, cat_dims, task)
        self.arch = arch
        self.bins_ = bins
        self.k = network.k if arch == "tabm" else 1

    @torch.no_grad()
    def _predict_tensors(self, x_cont, x_cat):
        self.network.eval()
        predictions = []
        for start in range(0, len(x_cont), PREDICT_BATCH_SIZE):
            output = self.network(
                x_cont[start:start + PREDICT_BATCH_SIZE] if x_cont.shape[1] else None,
                x_cat[start:start + PREDICT_BATCH_SIZE] if self.cat_dims else None,
            )[..., 0]  # (batch, k)
            if self.task == "classification":
                output = output.sigmoid()
            predictions.append(output.mean(dim=1).cpu())
        return (torch.cat(predictions) if predictions else torch.empty(0)).numpy()

    def predict(self, x_cont, x_cat):
        cont, cat = self._features(x_cont, x_cat)
        prediction = self._predict_tensors(cont.to(self.device), cat.to(self.device))
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"{ARCHS[self.arch]} produced nonfinite predictions")
        return prediction


def train_tabm(x_train_cont, y_train, x_test_cont, x_train_cat, x_test_cat, cat_dims,
               task="regression", seed=42, *, train_times, arch="tabm",
               max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE, verbose=25):
    """Return (1D test predictions, fitted model) for TabM or MLP-PLR.

    Pass raw continuous columns and integer categorical IDs separately.
    Regression fits the caller's target space; classification trains BCE and
    returns probabilities. arch is "tabm" or "mlp-plr".
    """
    if task not in {"regression", "classification"}:
        raise ValueError(f"Unsupported TabM task: {task}")
    if arch not in ARCHS:
        raise ValueError(f"Unsupported TabM architecture: {arch}")
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("Epochs, patience and batch size must be positive")
    if any(not isinstance(c, (int, np.integer)) or c < 1 for c in cat_dims):
        raise ValueError("Categorical cardinalities must be positive integers")
    name = ARCHS[arch]
    x_cont = np.asarray(x_train_cont, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float32)
    if x_cont.ndim != 2 or y.shape != (len(x_cont),) or len(train_times) != len(x_cont):
        raise ValueError("Training features, 1D targets and times must have matching lengths")
    if not np.isfinite(x_cont).all() or not np.isfinite(y).all():
        raise ValueError("Training features and targets must be finite")
    fit_idx, val_idx = train_val_split(train_times)
    if task == "classification":
        if not np.isin(y, [0, 1]).all() or not np.array_equal(np.unique(y[fit_idx]), [0, 1]):
            raise ValueError(f"Binary {name} fitting requires both labels 0 and 1")

    mean = x_cont[fit_idx].mean(axis=0)
    scale = x_cont[fit_idx].std(axis=0)
    scale[scale == 0] = 1.0
    bins = None
    if arch == "tabm" and x_cont.shape[1]:
        bins = fitting_bins((x_cont[fit_idx] - mean) / scale)

    torch.manual_seed(offset_seed(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = build_network(arch, x_cont.shape[1], cat_dims, bins).to(device)
    model = FittedTabM(network, mean, scale, cat_dims, task, arch, bins)
    cont, cat = model._features(x_cont, x_train_cat)
    cont, cat = cont.to(device), cat.to(device)
    targets = torch.from_numpy(y).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()
    rng = np.random.default_rng(offset_seed(seed))

    def batch_order():
        return fit_idx[rng.permutation(len(fit_idx))]

    def batch_loss(indices):
        output = network(cont[indices] if cont.shape[1] else None,
                         cat[indices] if cat_dims else None)[..., 0]  # (batch, k)
        # Mean of the k members' losses, not the loss of the mean prediction.
        return criterion(output, targets[indices, None].expand_as(output))

    val_index = torch.as_tensor(val_idx, device=device)
    fit_with_early_stopping(model, optimizer, batch_order, batch_loss,
                            (cont[val_index], cat[val_index]), y[val_idx],
                            name=name, max_epochs=max_epochs, patience=patience,
                            batch_size=batch_size, verbose=verbose)
    return model.predict(x_test_cont, x_test_cat), model
