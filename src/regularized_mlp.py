"""
Regularized embedding MLP: dropout + decoupled weight decay.
==============================================================================
Shared third model for the GBDT-vs-deep-learning ablation in bpc_forecast.py,
ket_forecast.py, notam_forecast.py and nvsc_forecast.py. Each of those scripts
already compares XGBoost against a plain from-scratch NumPy embedding MLP
(EmbeddingMLPClassifier / EmbeddingMLPRegressor / DualEmbeddingMLPRegressor);
this module adds the two cheapest ingredients of Kadra et al.'s
"regularization cocktail" - dropout and weight decay - on top of the same
embedding + continuous-feature architecture (see docs/notes/lit-notes.md /
docs/notes/tabular-dataset-dl-methods.md: "regularisation cocktails ... can beat
XGBoost", "well-tuned simple MLP/ResNet are competitive"), so each script's
comparison becomes GBDT vs. plain MLP vs. regularized MLP.

Generalizes the per-script embedding-MLP classes (one embedding table for
notam/ket, two for bpc/nvsc) into a single class that takes a list of
(n_categories, embed_dim) pairs - one per categorical axis - and a `task`
flag selecting linear-output/MSE (regression) or sigmoid-output/BCE
(classification), covering every shape used across the four scripts.
"""

import numpy as np

try:
    from .seeding import offset_seed
except ImportError:  # direct execution from src/
    from seeding import offset_seed

DEFAULT_DROPOUT = 0.3
DEFAULT_WEIGHT_DECAY = 1e-4


class RegularizedEmbeddingMLP:
    """
    input = [embedding_1 ; ... ; embedding_k ; continuous features]
    -> hidden(ReLU) -> dropout -> output (linear for regression, sigmoid for
    classification).

    Trained with mini-batch SGD using:
      - inverted dropout on the hidden layer (disabled at inference, so no
        rescaling is needed there), and
      - decoupled L2 weight decay on W1/W2 only (not biases or embedding
        tables) - applied straight to the weights each step (AdamW-style)
        rather than folded into the gradient.
    """

    def __init__(self, embed_sizes, n_continuous, n_hidden=32, lr=0.02,
                 dropout=DEFAULT_DROPOUT, weight_decay=DEFAULT_WEIGHT_DECAY,
                 task="regression", seed=42):
        if task not in ("regression", "classification"):
            raise ValueError(f"task must be 'regression' or 'classification', got {task!r}")
        rng = np.random.default_rng(offset_seed(seed))
        self.lr = lr
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.task = task
        self.embed_dims = [dim for _, dim in embed_sizes]

        self.E = [rng.normal(0.0, 0.1, size=(n_cat, dim)) for n_cat, dim in embed_sizes]

        n_in = sum(self.embed_dims) + n_continuous
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _forward(self, cat_idxs, x_cont, training, rng):
        emb = np.concatenate([E[idx] for E, idx in zip(self.E, cat_idxs)], axis=1)
        x = np.concatenate([emb, x_cont], axis=1)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)  # ReLU

        mask = None
        if training and self.dropout > 0:
            mask = (rng.random(a1.shape) >= self.dropout) / (1.0 - self.dropout)
            a1 = a1 * mask

        z2 = a1 @ self.W2 + self.b2
        out = self._sigmoid(z2) if self.task == "classification" else z2
        return x, z1, a1, mask, out

    def predict(self, cat_idxs, x_cont):
        _, _, _, _, out = self._forward(cat_idxs, x_cont, training=False, rng=None)
        return out.ravel()

    def fit(self, cat_idxs, x_cont, y, epochs=200, batch_size=256, print_every=50, seed=0):
        n = len(y)
        y = y.reshape(-1, 1)
        emb_dim_total = sum(self.embed_dims)
        rng = np.random.default_rng(offset_seed(seed))

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            total_loss = 0.0

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                cb = [c[idx] for c in cat_idxs]
                xb, yb = x_cont[idx], y[idx]
                bsz = len(idx)

                x, z1, a1, mask, out = self._forward(cb, xb, training=True, rng=rng)

                if self.task == "classification":
                    eps = 1e-9
                    loss = -np.mean(yb * np.log(out + eps) + (1 - yb) * np.log(1 - out + eps))
                    d_z2 = (out - yb) / bsz
                else:
                    loss = np.mean((out - yb) ** 2)
                    d_z2 = (2.0 / bsz) * (out - yb)
                total_loss += loss * bsz

                dW2 = a1.T @ d_z2
                db2 = d_z2.sum(axis=0)

                d_a1 = d_z2 @ self.W2.T
                if mask is not None:
                    d_a1 = d_a1 * mask  # dropout mask also gates the backward pass
                d_z1 = d_a1 * (z1 > 0.0)
                dW1 = x.T @ d_z1
                db1 = d_z1.sum(axis=0)
                d_emb = d_z1 @ self.W1[:emb_dim_total].T

                self.W2 -= self.lr * (dW2 + self.weight_decay * self.W2)
                self.b2 -= self.lr * db2
                self.W1 -= self.lr * (dW1 + self.weight_decay * self.W1)
                self.b1 -= self.lr * db1

                offset = 0
                for i, dim in enumerate(self.embed_dims):
                    d_e = d_emb[:, offset : offset + dim]
                    np.add.at(self.E[i], cb[i], -self.lr * d_e)
                    offset += dim

            if print_every and epoch % print_every == 0:
                print(f"  epoch {epoch:>4} | avg train loss = {total_loss / n:.4f}")
