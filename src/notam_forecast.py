"""
NOTAM / airspace-restriction forecasting: "will zone Z be reserved on day D?"
==============================================================================
Builds a daily (zone x day) panel from data/Apribojimas.csv restricted to the
most frequently-reserved danger/training zones (see docs/notes/notam-forecasting.md),
then compares three naive baselines against a GBDT (XGBoost) model, a
from-scratch NumPy MLP with a learned zone embedding, a dropout+weight-decay
regularized variant of that MLP, and TabNet (see tabnet_model.py) - the
tabular-classical vs. deep-learning comparison recommended in that doc.

Run directly: `python src/notam_forecast.py`
"""

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score

if __package__:
    from .seeding import XGB_N_JOBS, offset_seed
    from .catboost_model import fit_catboost_model
    from .regularized_mlp import RegularizedEmbeddingMLP
    from .tabnet_model import train_tabnet
    from .ft_transformer_model import train_ft_transformer
else:  # direct execution: python src/<dataset>_forecast.py
    from seeding import XGB_N_JOBS, offset_seed
    from catboost_model import fit_catboost_model
    from regularized_mlp import RegularizedEmbeddingMLP
    from tabnet_model import train_tabnet
    from ft_transformer_model import train_ft_transformer

MIN_ZONE_COUNT = 30   # keep zones reserved at least this many times (the "recurring" tier)
TEST_FRACTION = 0.2   # last 20% of days, by date, held out for testing
EMBED_DIM = 4

# =============================================================================
# 1. PANEL CONSTRUCTION  (one row per zone x day, label = was it reserved)
# =============================================================================

def load_panel(path="data/Apribojimas.csv", min_zone_count=MIN_ZONE_COUNT):
    df = pl.read_csv(path, columns=["rezervation_date", "zone_name"]).with_columns(
        pl.col("rezervation_date").str.to_date()
    )

    counts = df["zone_name"].value_counts()
    keep_zones = sorted(counts.filter(pl.col("count") >= min_zone_count)["zone_name"].to_list())
    df = df.filter(pl.col("zone_name").is_in(keep_zones))

    # Some zones get booked more than once on the same day (multiple time windows) -
    # collapse those down to a single positive label per (zone, day).
    active = df.select(["zone_name", "rezervation_date"]).unique().with_columns(active=pl.lit(1, dtype=pl.Int8))

    date_min, date_max = df["rezervation_date"].min(), df["rezervation_date"].max()
    dates = pl.date_range(date_min, date_max, "1d", eager=True)

    grid = pl.DataFrame({"zone_name": keep_zones}).join(pl.DataFrame({"rezervation_date": dates}), how="cross")
    panel = (
        grid.join(active, on=["zone_name", "rezervation_date"], how="left")
        .with_columns(pl.col("active").fill_null(0))
        .sort(["zone_name", "rezervation_date"])
    )
    print(f"load_panel: {len(keep_zones)} recurring zones (>= {min_zone_count} bookings), "
          f"{date_min} to {date_max}, {panel.shape[0]} zone-days, {int(panel['active'].sum())} positive")
    return panel


# =============================================================================
# 2. FEATURE ENGINEERING  (calendar + causal lags, all computed per-zone)
# =============================================================================

MAX_HORIZON = 7  # lag7 (same weekday last week) is only causal while horizon <= 7


def add_features(panel, horizon=1):
    """
    horizon: how many days ahead the target lies from the forecast origin
    (direct multi-horizon forecasting). lag1, rate7, rate30 and
    total_active_lag1 are taken as of origin t - horizon (lag1 = "latest day
    known at forecast time"); lag7 stays "same weekday last week", known while
    horizon <= MAX_HORIZON. horizon=1 is the original next-day setup exactly.
    """
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be in 1..{MAX_HORIZON}, got {horizon}")
    h = horizon
    panel = panel.with_columns(
        dow=pl.col("rezervation_date").dt.weekday(),
        month=pl.col("rezervation_date").dt.month(),
        doy=pl.col("rezervation_date").dt.ordinal_day(),
    )
    panel = panel.with_columns(
        lag1=pl.col("active").shift(h).over("zone_name"),
        lag7=pl.col("active").shift(7).over("zone_name"),
        rate7=pl.col("active").shift(h).over("zone_name").rolling_mean(window_size=7),
        rate30=pl.col("active").shift(h).over("zone_name").rolling_mean(window_size=30),
    )

    # Cross-zone context: how many (kept) zones were active system-wide yesterday -
    # captures exercise days where several zones get booked together.
    daily_total = (
        panel.group_by("rezervation_date")
        .agg(pl.col("active").sum().alias("total_active"))
        .sort("rezervation_date")
        .with_columns(total_active_lag1=pl.col("total_active").shift(h))
        .select(["rezervation_date", "total_active_lag1"])
    )
    panel = panel.join(daily_total, on="rezervation_date", how="left")

    zone_ids = {z: i for i, z in enumerate(sorted(panel["zone_name"].unique().to_list()))}
    panel = panel.with_columns(
        zone_id=pl.col("zone_name").replace_strict(zone_ids).cast(pl.Int32)
    )

    # Drops the first `max(lag window)` days per zone, which have no history yet.
    return panel.drop_nulls(), zone_ids


FEATURE_COLS = ["dow", "month", "doy", "lag1", "lag7", "rate7", "rate30", "total_active_lag1"]


def split_point(panel, test_fraction=TEST_FRACTION):
    """First test date: the last `test_fraction` of days form the test set."""
    dates = panel["rezervation_date"].unique().sort()
    return dates[-max(1, int(len(dates) * test_fraction))]


def time_split(panel, test_fraction=TEST_FRACTION, split_period=None):
    """Chronological split by calendar date - last `test_fraction` of days is the test set.
    split_period (a date) pins the boundary explicitly, as in the monthly scripts."""
    split_date = split_period if split_period is not None else split_point(panel, test_fraction)
    train = panel.filter(pl.col("rezervation_date") < split_date)
    test = panel.filter(pl.col("rezervation_date") >= split_date)
    print(f"time_split: train {train.shape[0]} rows (< {split_date}), test {test.shape[0]} rows (>= {split_date})")
    return train, test


# =============================================================================
# 3. METRICS + NAIVE BASELINES
# =============================================================================

def classification_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "roc_auc": auc}


def naive_always_inactive(test):
    """Majority-class baseline: a given zone is inactive on most days."""
    return np.zeros(test.shape[0])


def naive_yesterday(test):
    """Persistence baseline: predict the target day = the latest day known at the forecast
    origin (yesterday at horizon 1), for this same zone."""
    return test["lag1"].to_numpy().astype(float)


def naive_zone_rate(train, test):
    """Predict each zone's own historical activation rate from the train split."""
    rates = train.group_by("zone_name").agg(pl.col("active").mean().alias("rate"))
    overall_rate = train["active"].mean()
    pred = (
        test.select("zone_name")
        .join(rates, on="zone_name", how="left")
        .with_columns(pl.col("rate").fill_null(overall_rate))["rate"]
        .to_numpy()
    )
    return pred


def report(name, y_true, y_prob):
    m = classification_metrics(y_true, y_prob)
    print(f"  {name:<24} acc={m['accuracy']:.3f}  prec={m['precision']:.3f}  "
          f"recall={m['recall']:.3f}  f1={m['f1']:.3f}  auc={m['roc_auc']:.3f}")
    return m


# =============================================================================
# 4. XGBOOST (GBDT) MODEL
# =============================================================================

def fit_xgboost(train, test, zone_ids, extra_cols=()):
    # zone_id is passed as a plain integer feature (no pandas/pyarrow categorical dtype
    # needed) - a GBDT can still separate zones across many trees/splits even though the
    # encoding is nominally ordinal. extra_cols: additional feature columns (see
    # notam_exog_forecast.py); empty for the main comparison.
    cols = FEATURE_COLS + list(extra_cols) + ["zone_id"]

    x_train = train.select(cols).to_numpy()
    y_train = train["active"].to_numpy()
    x_test = test.select(cols).to_numpy()

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="logloss",
        random_state=offset_seed(42),
        n_jobs=XGB_N_JOBS,
    )
    model.fit(x_train, y_train)
    y_prob = model.predict_proba(x_test)[:, 1]
    return y_prob, model


def fit_catboost(train, test, zone_ids, iterations=None):
    """CatBoost on the same inputs as fit_xgboost; ID column(s) as categorical features."""
    return fit_catboost_model(train, test, FEATURE_COLS, ["zone_id"], "active", classification=True,
                              iterations=iterations)


# =============================================================================
# 5. NUMPY MLP WITH A LEARNED ZONE EMBEDDING  (deep-learning counterpart)
# =============================================================================

class EmbeddingMLPClassifier:
    """
    input = [zone_embedding ; continuous features] -> hidden(ReLU) -> sigmoid.
    From-scratch NumPy MLP
    extended with a lookup-table embedding so the model can learn a per-zone
    "baseline propensity" representation instead of treating zone_id as a raw number.
    """

    def __init__(self, n_zones, n_continuous, embed_dim=EMBED_DIM, n_hidden=32, lr=0.05, seed=42):
        rng = np.random.default_rng(offset_seed(seed))
        self.lr = lr
        self.embed_dim = embed_dim

        self.E = rng.normal(0.0, 0.1, size=(n_zones, embed_dim))

        n_in = embed_dim + n_continuous
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _forward(self, zone_idx, x_cont):
        emb = self.E[zone_idx]
        x = np.concatenate([emb, x_cont], axis=1)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        p = self._sigmoid(z2)
        return x, z1, a1, p

    def predict(self, zone_idx, x_cont):
        _, _, _, p = self._forward(zone_idx, x_cont)
        return p.ravel()

    def fit(self, zone_idx, x_cont, y, epochs=256, batch_size=256, print_every=10):
        n = len(y)
        y = y.reshape(-1, 1)

        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(n)
            total_loss = 0.0

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                zb, xb, yb = zone_idx[idx], x_cont[idx], y[idx]
                bsz = len(idx)

                x, z1, a1, p = self._forward(zb, xb)
                eps = 1e-9
                loss = -np.mean(yb * np.log(p + eps) + (1 - yb) * np.log(1 - p + eps))
                total_loss += loss * bsz

                d_z2 = (p - yb) / bsz               # binary cross-entropy + sigmoid gradient
                dW2 = a1.T @ d_z2
                db2 = d_z2.sum(axis=0)

                d_a1 = d_z2 @ self.W2.T
                d_z1 = d_a1 * (z1 > 0.0)
                dW1 = x.T @ d_z1
                db1 = d_z1.sum(axis=0)
                d_emb = d_z1 @ self.W1[: self.embed_dim].T

                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                np.add.at(self.E, zb, -self.lr * d_emb)

            if print_every and epoch % print_every == 0:
                print(f"  epoch {epoch:>4} | avg train BCE = {total_loss / n:.4f}")


def fit_embedding_mlp(train, test, zone_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    z_train = train["zone_id"].to_numpy()
    z_test = test["zone_id"].to_numpy()
    y_train = train["active"].to_numpy().astype(float)

    model = EmbeddingMLPClassifier(n_zones=len(zone_ids), n_continuous=len(cont_cols))
    model.fit(z_train, x_train, y_train)
    y_prob = model.predict(z_test, x_test)
    return y_prob, model


# =============================================================================
# 5b. REGULARIZED EMBEDDING MLP  (dropout + weight decay - see regularized_mlp.py)
# =============================================================================

def fit_regularized_mlp(train, test, zone_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    z_train = train["zone_id"].to_numpy()
    z_test = test["zone_id"].to_numpy()
    y_train = train["active"].to_numpy().astype(float)

    model = RegularizedEmbeddingMLP(
        embed_sizes=[(len(zone_ids), EMBED_DIM)], n_continuous=len(cont_cols),
        lr=0.05, task="classification",
    )
    model.fit([z_train], x_train, y_train, epochs=256)
    y_prob = model.predict([z_test], x_test)
    return y_prob, model


# =============================================================================
# 5c. TABNET  (see tabnet_model.py)
# =============================================================================

# TabNet hyperparameters selected on validation (never test) by tune_tabnet.py -
# results in cache/tabnet_tuning.json (winning validation auc).
TABNET_PARAMS = {"n_d": 32, "n_a": 32, "n_steps": 3, "gamma": 1.3}


def fit_tabnet(train, test, zone_ids, params=None):
    cont_cols = FEATURE_COLS
    if params is None:
        params = TABNET_PARAMS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train_cont = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test_cont = (test.select(cont_cols).to_numpy() - mu) / sigma
    z_train = train["zone_id"].to_numpy().reshape(-1, 1)
    z_test = test["zone_id"].to_numpy().reshape(-1, 1)

    x_train = np.concatenate([x_train_cont, z_train], axis=1).astype(np.float32)
    x_test = np.concatenate([x_test_cont, z_test], axis=1).astype(np.float32)
    y_train = train["active"].to_numpy().astype(float)

    y_prob, model = train_tabnet(
        x_train, y_train, x_test,
        cat_idxs=[len(cont_cols)], cat_dims=[len(zone_ids)], cat_emb_dim=[EMBED_DIM],
        task="classification", train_times=train["rezervation_date"].to_numpy(),
        params=params,
    )
    return y_prob, model


def fit_ft_transformer(train, test, zone_ids):
    """Fit FT-Transformer using raw features and chronological validation."""
    cat_cols = ['zone_id']
    y_train = train["active"].to_numpy().astype(float)
    prediction, model = train_ft_transformer(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(zone_ids)],
        task="classification", train_times=train["rezervation_date"].to_numpy(),
    )
    return prediction, model


ARCH_NAMES = {"tabm": "TabM", "mlp-plr": "MLP-PLR"}


def _fit_tabm_family(train, test, zone_ids, arch):
    """Fit TabM or MLP-PLR on raw features and chronological validation."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabm_model import train_tabm
    else:
        from tabm_model import train_tabm
    cat_cols = ['zone_id']
    y_train = train["active"].to_numpy().astype(float)
    prediction, model = train_tabm(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(zone_ids)], task="classification", train_times=train["rezervation_date"].to_numpy(), arch=arch,
    )
    return prediction, model


def fit_tabm(train, test, zone_ids):
    """Fit TabM on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, zone_ids, "tabm")


def fit_mlp_plr(train, test, zone_ids):
    """Fit MLP-PLR on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, zone_ids, "mlp-plr")


def fit_tabpfn(train, test, zone_ids, version="v2.5"):
    """Fit TabPFN (version "v2.5" = method "TabPFN", "v3.5" = "TabPFN-3.5") on the same inputs
    as fit_ft_transformer (context-subsampled by period)."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabpfn_model import train_tabpfn
    else:
        from tabpfn_model import train_tabpfn
    cat_cols = ['zone_id']
    x_train = np.concatenate([train.select(FEATURE_COLS).to_numpy(), train.select(cat_cols).to_numpy()], axis=1)
    x_test = np.concatenate([test.select(FEATURE_COLS).to_numpy(), test.select(cat_cols).to_numpy()], axis=1)
    cat_idxs = list(range(len(FEATURE_COLS), len(FEATURE_COLS) + len(cat_cols)))
    y_train = train["active"].to_numpy().astype(float)
    prediction, model = train_tabpfn(
        x_train, y_train, x_test, cat_idxs, task="classification", train_times=train["rezervation_date"].to_numpy(), version=version,
    )
    return prediction, model


# =============================================================================
# 6. MAIN
# =============================================================================

if __name__ == "__main__":
    panel = load_panel()
    panel, zone_ids = add_features(panel)
    train, test = time_split(panel)

    y_test = test["active"].to_numpy().astype(float)

    print("\nTest-set results (naive baselines vs. models):")
    report("always-inactive", y_test, naive_always_inactive(test))
    report("yesterday-persistence", y_test, naive_yesterday(test))
    report("zone-historical-rate", y_test, naive_zone_rate(train, test))

    xgb_prob, _ = fit_xgboost(train, test, zone_ids)
    report("XGBoost (GBDT)", y_test, xgb_prob)

    print("Training embedding MLP...")
    mlp_prob, _ = fit_embedding_mlp(train, test, zone_ids)
    report("Embedding MLP (NumPy)", y_test, mlp_prob)

    print("Training regularized MLP (dropout + weight decay)...")
    reg_prob, _ = fit_regularized_mlp(train, test, zone_ids)
    report("Regularized MLP (NumPy)", y_test, reg_prob)

    print("Training TabNet...")
    tabnet_prob, _ = fit_tabnet(train, test, zone_ids)
    report("TabNet", y_test, tabnet_prob)

    print("Training FT-Transformer...")
    ft_prob, _ = fit_ft_transformer(train, test, zone_ids)
    report("FT-Transformer", y_test, ft_prob)
