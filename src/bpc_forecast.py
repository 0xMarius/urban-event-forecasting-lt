"""
Emergency call forecasting
How many calls will municipality M get for event category C next month?

1. Builds a municipality x event-category x month panel from data/IvykiuSavivaldybes.csv
2. Adds features from data/IvykiuLaikas.csv: the fraction of events occuring between night (22:00-06:00), weekend and weekday. They describe the category's temporal distribution.
3. Runs tabular-classical (XGBoost) vs. deep-learning (NumPy MLP with
municipality + category embeddings) ablation as src/notam_forecast.py.

The "category" axis can be either the ~11 top-level groups from
`IvykiuKlasifikatorius.aukstesnis_ivykio_tipas` (default) or the ~154 leaf
event-type codes (`ivykio_tipo_kodas`) - see docs/notes/bpc-forecasting.md's
"possible next steps" for why that's worth comparing.

Besides the usual naive-baseline/GBDT/MLP metric comparison, this script also answers the
practical question the panel is built to ask - "when, where and why am I likely to need to call
112?" - by aggregating the test-period actual counts and all available models' predictions by
calendar month / municipality / category and plotting them side by side
(plot_risk_breakdown(), saved to bpc_risk_breakdown_<granularity>.png). Direct adaptation of
nvsc_forecast.py's plot_risk_breakdown() ("when, where and with what am I likely to get sick?") -
same (label x municipality x month) panel shape, "category" (why a call is needed) standing in
for NVSC's "diagnosis" (with what you get sick).

Run directly: `python src/bpc_forecast.py` (top-level categories) or
`python src/bpc_forecast.py --granularity leaf` (154 leaf event types).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb

if __package__:
    from .seeding import XGB_N_JOBS, offset_seed
    from .catboost_model import fit_catboost_model
    from .count_panel import (  # some names are re-exported for main.py and the weather scripts
        mae, mape, naive_persistence, rmse, rmsle, skill_score, split_point, time_split,  # noqa: F401
    )
    from .regularized_mlp import RegularizedEmbeddingMLP
    from .tabnet_model import train_tabnet
    from .ft_transformer_model import train_ft_transformer
else:  # direct execution: python src/<dataset>_forecast.py
    from seeding import XGB_N_JOBS, offset_seed
    from catboost_model import fit_catboost_model
    from count_panel import (  # some names are re-exported for main.py and the weather scripts
        mae, mape, naive_persistence, rmse, rmsle, skill_score, split_point, time_split,  # noqa: F401
    )
    from regularized_mlp import RegularizedEmbeddingMLP
    from tabnet_model import train_tabnet
    from ft_transformer_model import train_ft_transformer

MIN_CATEGORY_TOTAL = 10  # keep top-level categories with at least this many events overall
MIN_LEAF_TOTAL = 3       # keep leaf event-types with at least this many events overall
MUNI_EMBED_DIM = 4
CAT_EMBED_DIM = 3         # widened automatically for the leaf granularity - see fit_embedding_mlp
RISK_TOP_N = 10           # how many municipalities/categories to show in plot_risk_breakdown's "where"/"why" panels
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}
WEEKEND_DAYS = {6, 7}  # savaites_diena: 1=Monday .. 7=Sunday (ISO)

# Which classifier column to group events by, and how many events a group
# needs to be kept, per granularity (see load_panel/load_category_time_profile).
GRANULARITIES = {
    "category": {"label_col": "aukstesnis_ivykio_tipas", "min_total": MIN_CATEGORY_TOTAL},
    "leaf": {"label_col": "ivykio_tipo_kodas", "min_total": MIN_LEAF_TOTAL},
}

# Per-granularity TabNet hyperparameters, selected on validation (never test)
# by tune_tabnet.py - results in cache/tabnet_tuning.json. "leaf" keeps the
# library defaults: no grid config beat them there.
TABNET_PARAMS = {
    "category": {"lr": 0.01},
    "leaf": {},
}

# =============================================================================
# 1. PANEL CONSTRUCTION  (one row per municipality x category x month)
# =============================================================================

def load_classifier(path="data/IvykiuKlasifikatorius.csv", label_col="aukstesnis_ivykio_tipas"):
    """Maps the per-leaf-type UUID (`ivykio_tipo_kodas._id` elsewhere) to a
    label from `label_col`: either its top-level category
    (`aukstesnis_ivykio_tipas`, e.g. "4.3.11" -> "GMP Ãƒâ€žÃ‚Â¯vykiai") or the leaf
    event-type code itself (`ivykio_tipo_kodas`, e.g. "4.3.11" -> "4.3.11")."""
    return pl.read_csv(path, columns=["_id", label_col]).rename({label_col: "category"})


def load_panel(sav_path="data/IvykiuSavivaldybes.csv", label_col="aukstesnis_ivykio_tipas",
                min_category_total=MIN_CATEGORY_TOTAL):
    classifier = load_classifier(label_col=label_col)

    events = pl.read_csv(
        sav_path,
        columns=["ivykio_tipo_kodas._id", "savivaldybe", "metai", "menuo", "ivykiu_skaicius"],
    ).join(classifier, left_on="ivykio_tipo_kodas._id", right_on="_id")

    cat_totals = events.group_by("category").agg(pl.col("ivykiu_skaicius").sum().alias("total"))
    keep_categories = sorted(
        cat_totals.filter(pl.col("total") >= min_category_total)["category"].to_list()
    )
    print("load_panel: category totals\n", cat_totals.sort("total", descending=True))
    print(f"load_panel: keeping {len(keep_categories)} categories (>= {min_category_total} events): {keep_categories}")

    events = events.filter(pl.col("category").is_in(keep_categories)).with_columns(
        period=pl.col("metai") * 12 + pl.col("menuo")
    )

    # Collapse leaf types into their top-level category: several leaf codes can
    # contribute to the same (municipality, category, month) cell.
    counts = events.group_by(["savivaldybe", "category", "period"]).agg(
        pl.col("ivykiu_skaicius").sum().alias("count")
    )

    municipalities = sorted(counts["savivaldybe"].unique().to_list())
    period_min, period_max = counts["period"].min(), counts["period"].max()
    periods = pl.DataFrame({"period": list(range(period_min, period_max + 1))})

    grid = (
        pl.DataFrame({"savivaldybe": municipalities})
        .join(pl.DataFrame({"category": keep_categories}), how="cross")
        .join(periods, how="cross")
    )
    panel = (
        grid.join(counts, on=["savivaldybe", "category", "period"], how="left")
        .with_columns(pl.col("count").fill_null(0))
        .sort(["savivaldybe", "category", "period"])
    )

    # Data-quality gap: one calendar month has *every single* (municipality,
    # category) series reporting exactly 0, and the next month is a partial
    # recovery (~4% of the typical monthly total) - a nationwide reporting
    # outage, not a real nationwide stand-down of the 112 service. Treating
    # these as genuine zeros would poison lag/rolling features (both for the
    # affected months and, via rolling windows, the few months after) and
    # badly mislead both models. Drop those calendar months from the panel
    # entirely instead of imputing: lag1/lag2/rate3 then simply skip over the
    # gap to the last *reported* month for that series.
    period_totals = panel.group_by("period").agg(pl.col("count").sum().alias("total"))
    typical_total = period_totals["total"].median()
    bad_periods = period_totals.filter(pl.col("total") < 0.1 * typical_total)["period"].to_list()
    if bad_periods:
        print(f"load_panel: dropping {len(bad_periods)} month(s) with a reporting outage "
              f"(< 10% of typical total events): {sorted(bad_periods)}")
        panel = panel.filter(~pl.col("period").is_in(bad_periods))

    print(f"load_panel: {len(municipalities)} municipalities x {len(keep_categories)} categories x "
          f"{panel['period'].n_unique()} months = {panel.shape[0]} rows, {int(panel['count'].sum())} total events")
    return panel, keep_categories, municipalities


# =============================================================================
# 2. CATEGORY-LEVEL TEMPORAL PROFILE  (from IvykiuLaikas - a prior, not a join)
# =============================================================================

def load_category_time_profile(laikas_path="data/IvykiuLaikas.csv", label_col="aukstesnis_ivykio_tipas"):
    """
    IvykiuLaikas has no location and no specific date (see
    docs/notes/why-bpc-cannot-be-forecast-spatiotemporally.md), so it can't be
    joined per-event. Instead, summarize each category's weekday/hour
    distribution into static features (night share, weekend share, hour
    entropy) and attach those to every (municipality, category) row - the
    same "seasonal prior" role weather/calendar features play elsewhere.
    """
    classifier = load_classifier(label_col=label_col)
    laikas = pl.read_csv(
        laikas_path, columns=["ivykio_tipo_kodas._id", "savaites_diena", "valanda", "ivykiu_skaicius"]
    ).join(classifier, left_on="ivykio_tipo_kodas._id", right_on="_id")

    totals = laikas.group_by("category").agg(pl.col("ivykiu_skaicius").sum().alias("total"))
    night = (
        laikas.filter(pl.col("valanda").is_in(NIGHT_HOURS))
        .group_by("category")
        .agg(pl.col("ivykiu_skaicius").sum().alias("night_count"))
    )
    weekend = (
        laikas.filter(pl.col("savaites_diena").is_in(WEEKEND_DAYS))
        .group_by("category")
        .agg(pl.col("ivykiu_skaicius").sum().alias("weekend_count"))
    )
    hour_dist = (
        laikas.group_by(["category", "valanda"])
        .agg(pl.col("ivykiu_skaicius").sum().alias("hour_count"))
        .join(totals, on="category")
        .with_columns(p=pl.col("hour_count") / pl.col("total"))
    )
    entropy = hour_dist.group_by("category").agg(
        (-(pl.col("p") * pl.col("p").log())).sum().alias("hour_entropy")
    )

    profile = (
        totals.join(night, on="category", how="left")
        .join(weekend, on="category", how="left")
        .join(entropy, on="category", how="left")
        .with_columns(
            night_share=pl.col("night_count").fill_null(0) / pl.col("total"),
            weekend_share=pl.col("weekend_count").fill_null(0) / pl.col("total"),
            hour_entropy=pl.col("hour_entropy").fill_null(0.0),
        )
        .select(["category", "night_share", "weekend_share", "hour_entropy"])
    )
    return profile


# =============================================================================
# 3. FEATURE ENGINEERING  (calendar + causal lags, all computed per-series)
# =============================================================================

MAX_HORIZON = 3  # 20-month panel with a 3-month test period


def add_features(panel, categories, municipalities, label_col="aukstesnis_ivykio_tipas", horizon=1):
    """
    horizon: how many periods ahead the target lies from the forecast origin
    (direct multi-horizon forecasting). All "recent" features - lags, rate3,
    total_lag1 - are taken as of origin t - horizon, so lag1 is "the latest
    value known at forecast time" (shift(horizon)), not literally the previous
    period. horizon=1 is the original one-step-ahead setup exactly.
    """
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be in 1..{MAX_HORIZON}, got {horizon}")
    h = horizon
    # NOTE: the panel only spans ~22 months (see docs/notes/bpc-forecasting.md), so a
    # year-over-year lag (lag12) would both be unreliable (< 2 full cycles) and
    # throw away more than half the already-short series as warm-up. Stick to
    # short lags/rolling stats that fit within one year of history.
    panel = panel.with_columns(month=((pl.col("period") - 1) % 12 + 1))
    panel = panel.with_columns(
        lag1=pl.col("count").shift(h).over(["savivaldybe", "category"]),
        lag2=pl.col("count").shift(h + 1).over(["savivaldybe", "category"]),
        rate3=pl.col("count").shift(h).over(["savivaldybe", "category"]).rolling_mean(window_size=3),
    )

    # Cross-series context: total events system-wide last month (captures
    # months with widespread spikes, e.g. storms/holidays affecting everyone).
    monthly_total = (
        panel.group_by("period")
        .agg(pl.col("count").sum().alias("total_count"))
        .sort("period")
        .with_columns(total_lag1=pl.col("total_count").shift(h))
        .select(["period", "total_lag1"])
    )
    panel = panel.join(monthly_total, on="period", how="left")

    panel = panel.join(load_category_time_profile(label_col=label_col), on="category", how="left")

    muni_ids = {m: i for i, m in enumerate(municipalities)}
    cat_ids = {c: i for i, c in enumerate(categories)}
    panel = panel.with_columns(
        muni_id=pl.col("savivaldybe").replace_strict(muni_ids).cast(pl.Int32),
        cat_id=pl.col("category").replace_strict(cat_ids).cast(pl.Int32),
    )

    # Drops the first 3 months per series (rate3 warm-up).
    return panel.drop_nulls(), muni_ids, cat_ids


FEATURE_COLS = ["month", "lag1", "lag2", "rate3", "total_lag1", "night_share", "weekend_share", "hour_entropy"]


# =============================================================================
# 4. METRICS + NAIVE BASELINES  (metrics and split: count_panel.py)
# =============================================================================

def naive_series_mean(train, test):
    """Predict each (municipality, category) series' own historical mean count."""
    means = train.group_by(["savivaldybe", "category"]).agg(pl.col("count").mean().alias("mean_count"))
    overall_mean = train["count"].mean()
    pred = (
        test.select(["savivaldybe", "category"])
        .join(means, on=["savivaldybe", "category"], how="left")
        .with_columns(pl.col("mean_count").fill_null(overall_mean))["mean_count"]
        .to_numpy()
    )
    return pred


def report(name, y_true, y_pred, baseline_rmsle=None):
    m_mae, m_rmse, m_mape = mae(y_pred, y_true), rmse(y_pred, y_true), mape(y_pred, y_true)
    m_rmsle = rmsle(y_pred, y_true)
    skill = f"  skill(rmsle)={skill_score(m_rmsle, baseline_rmsle):+.3f}" if baseline_rmsle else ""
    print(f"  {name:<22} mae={m_mae:8.2f}  rmse={m_rmse:9.2f}  mape={m_mape:6.1f}%  rmsle={m_rmsle:.3f}{skill}")
    return m_rmsle


# =============================================================================
# 5. XGBOOST (GBDT) MODEL
# =============================================================================

def fit_xgboost(train, test):
    cols = FEATURE_COLS + ["muni_id", "cat_id"]

    x_train = train.select(cols).to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    x_test = test.select(cols).to_numpy()

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=offset_seed(42),
        n_jobs=XGB_N_JOBS,
    )
    model.fit(x_train, y_train)
    y_pred = np.expm1(model.predict(x_test))
    return np.clip(y_pred, 0, None), model


def fit_catboost(train, test, iterations=None):
    """CatBoost on the same inputs as fit_xgboost; ID column(s) as categorical features."""
    return fit_catboost_model(train, test, FEATURE_COLS, ["muni_id", "cat_id"], "count", iterations=iterations)


# =============================================================================
# 6. NUMPY MLP WITH MUNICIPALITY + CATEGORY EMBEDDINGS  (deep-learning counterpart)
# =============================================================================

class DualEmbeddingMLPRegressor:
    """
    input = [municipality_embedding ; category_embedding ; continuous features]
    -> hidden(ReLU) -> linear output, trained on log1p(count) with MSE.
    Same from-scratch NumPy style as
    notam_forecast.py's EmbeddingMLPClassifier, extended to two embedding
    tables instead of one.
    """

    def __init__(self, n_municipalities, n_categories, n_continuous,
                 muni_embed_dim=MUNI_EMBED_DIM, cat_embed_dim=CAT_EMBED_DIM,
                 n_hidden=32, lr=0.02, seed=42):
        rng = np.random.default_rng(offset_seed(seed))
        self.lr = lr
        self.muni_embed_dim = muni_embed_dim
        self.cat_embed_dim = cat_embed_dim

        self.E_muni = rng.normal(0.0, 0.1, size=(n_municipalities, muni_embed_dim))
        self.E_cat = rng.normal(0.0, 0.1, size=(n_categories, cat_embed_dim))

        n_in = muni_embed_dim + cat_embed_dim + n_continuous
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    def _forward(self, muni_idx, cat_idx, x_cont):
        emb = np.concatenate([self.E_muni[muni_idx], self.E_cat[cat_idx]], axis=1)
        x = np.concatenate([emb, x_cont], axis=1)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)          # ReLU
        z2 = a1 @ self.W2 + self.b2        # linear output (log1p(count) scale)
        return x, z1, a1, z2

    def predict(self, muni_idx, cat_idx, x_cont):
        _, _, _, z2 = self._forward(muni_idx, cat_idx, x_cont)
        return z2.ravel()

    def fit(self, muni_idx, cat_idx, x_cont, y, epochs=200, batch_size=256, print_every=50, seed=0):
        n = len(y)
        y = y.reshape(-1, 1)
        emb_dim = self.muni_embed_dim + self.cat_embed_dim
        rng = np.random.default_rng(offset_seed(seed))

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            total_loss = 0.0

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                mb, cb, xb, yb = muni_idx[idx], cat_idx[idx], x_cont[idx], y[idx]
                bsz = len(idx)

                x, z1, a1, z2 = self._forward(mb, cb, xb)

                loss = np.mean((z2 - yb) ** 2)
                total_loss += loss * bsz

                d_z2 = (2.0 / bsz) * (z2 - yb)
                dW2 = a1.T @ d_z2
                db2 = d_z2.sum(axis=0)

                d_a1 = d_z2 @ self.W2.T
                d_z1 = d_a1 * (z1 > 0.0)
                dW1 = x.T @ d_z1
                db1 = d_z1.sum(axis=0)
                d_emb = d_z1 @ self.W1[:emb_dim].T
                d_emb_muni = d_emb[:, : self.muni_embed_dim]
                d_emb_cat = d_emb[:, self.muni_embed_dim :]

                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                np.add.at(self.E_muni, mb, -self.lr * d_emb_muni)
                np.add.at(self.E_cat, cb, -self.lr * d_emb_cat)

            if print_every and epoch % print_every == 0:
                print(f"  epoch {epoch:>4} | avg train MSE (log1p scale) = {total_loss / n:.4f}")


def fit_embedding_mlp(train, test, muni_ids, cat_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, c_train = train["muni_id"].to_numpy(), train["cat_id"].to_numpy()
    m_test, c_test = test["muni_id"].to_numpy(), test["cat_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Widen the category embedding when there are many more categories to
    # represent (154 leaf types vs. 11 top-level groups) - 3 dims is plenty
    # for 11 one-hot-ish groups but would badly bottleneck ~150 leaf types.
    cat_embed_dim = CAT_EMBED_DIM if len(cat_ids) <= 20 else 8

    model = DualEmbeddingMLPRegressor(
        n_municipalities=len(muni_ids), n_categories=len(cat_ids), n_continuous=len(cont_cols),
        cat_embed_dim=cat_embed_dim,
    )
    model.fit(m_train, c_train, x_train, y_train)
    y_pred = np.expm1(model.predict(m_test, c_test, x_test))
    return np.clip(y_pred, 0, None), model


# =============================================================================
# 6b. REGULARIZED EMBEDDING MLP  (dropout + weight decay - see regularized_mlp.py)
# =============================================================================

def fit_regularized_mlp(train, test, muni_ids, cat_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, c_train = train["muni_id"].to_numpy(), train["cat_id"].to_numpy()
    m_test, c_test = test["muni_id"].to_numpy(), test["cat_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Same embedding-width widening rule as fit_embedding_mlp above.
    cat_embed_dim = CAT_EMBED_DIM if len(cat_ids) <= 20 else 8

    model = RegularizedEmbeddingMLP(
        embed_sizes=[(len(muni_ids), MUNI_EMBED_DIM), (len(cat_ids), cat_embed_dim)],
        n_continuous=len(cont_cols),
    )
    model.fit([m_train, c_train], x_train, y_train)
    y_pred = np.expm1(model.predict([m_test, c_test], x_test))
    return np.clip(y_pred, 0, None), model


# =============================================================================
# 6c. TABNET  (see tabnet_model.py)
# =============================================================================

def fit_tabnet(train, test, muni_ids, cat_ids, params=None, granularity=None, cont_cols=FEATURE_COLS):
    if params is None:
        # "category" mirrors the __main__ default granularity.
        params = TABNET_PARAMS.get(granularity or "category", {})

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train_cont = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test_cont = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, c_train = train["muni_id"].to_numpy().reshape(-1, 1), train["cat_id"].to_numpy().reshape(-1, 1)
    m_test, c_test = test["muni_id"].to_numpy().reshape(-1, 1), test["cat_id"].to_numpy().reshape(-1, 1)

    x_train = np.concatenate([x_train_cont, m_train, c_train], axis=1).astype(np.float32)
    x_test = np.concatenate([x_test_cont, m_test, c_test], axis=1).astype(np.float32)
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Same embedding-width widening rule as fit_embedding_mlp above.
    cat_embed_dim = CAT_EMBED_DIM if len(cat_ids) <= 20 else 8

    y_pred, model = train_tabnet(
        x_train, y_train, x_test,
        cat_idxs=[len(cont_cols), len(cont_cols) + 1],
        cat_dims=[len(muni_ids), len(cat_ids)],
        cat_emb_dim=[MUNI_EMBED_DIM, cat_embed_dim],
        task="regression", train_times=train["period"].to_numpy(),
        params=params,
    )
    return np.clip(np.expm1(y_pred), 0, None), model


def fit_ft_transformer(train, test, muni_ids, cat_ids):
    """Fit FT-Transformer using raw features and chronological validation."""
    cat_cols = ['muni_id', 'cat_id']
    y_train = train["count"].to_numpy().astype(float)
    y_train = np.log1p(y_train)
    prediction, model = train_ft_transformer(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(muni_ids), len(cat_ids)],
        task="regression", train_times=train["period"].to_numpy(),
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError("FT-Transformer count predictions overflowed")
    return np.clip(counts, 0, None), model


ARCH_NAMES = {"tabm": "TabM", "mlp-plr": "MLP-PLR"}


def _fit_tabm_family(train, test, muni_ids, cat_ids, arch):
    """Fit TabM or MLP-PLR on raw features and chronological validation."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabm_model import train_tabm
    else:
        from tabm_model import train_tabm
    cat_cols = ['muni_id', 'cat_id']
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    prediction, model = train_tabm(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(muni_ids), len(cat_ids)], task="regression", train_times=train["period"].to_numpy(), arch=arch,
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError(f"{ARCH_NAMES[arch]} count predictions overflowed")
    return np.clip(counts, 0, None), model


def fit_tabm(train, test, muni_ids, cat_ids):
    """Fit TabM on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, muni_ids, cat_ids, "tabm")


def fit_mlp_plr(train, test, muni_ids, cat_ids):
    """Fit MLP-PLR on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, muni_ids, cat_ids, "mlp-plr")


def fit_tabpfn(train, test, muni_ids, cat_ids, version="v2.5"):
    """Fit TabPFN (version "v2.5" = method "TabPFN", "v3.5" = "TabPFN-3.5") on the same inputs
    as fit_ft_transformer (context-subsampled by period)."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabpfn_model import train_tabpfn
    else:
        from tabpfn_model import train_tabpfn
    cat_cols = ['muni_id', 'cat_id']
    x_train = np.concatenate([train.select(FEATURE_COLS).to_numpy(), train.select(cat_cols).to_numpy()], axis=1)
    x_test = np.concatenate([test.select(FEATURE_COLS).to_numpy(), test.select(cat_cols).to_numpy()], axis=1)
    cat_idxs = list(range(len(FEATURE_COLS), len(FEATURE_COLS) + len(cat_cols)))
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    prediction, model = train_tabpfn(
        x_train, y_train, x_test, cat_idxs, task="regression", train_times=train["period"].to_numpy(), version=version,
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError("TabPFN count predictions overflowed")
    return np.clip(counts, 0, None), model


# =============================================================================
# 7. RISK BREAKDOWN  ("when, where and why am I likely to need to call 112?")
# =============================================================================

def build_risk_table(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred=None):
    """Attaches each model's test-period predicted counts, alongside the
    actual count, to the test panel's month/municipality/category columns -
    the input to plot_risk_breakdown()'s when/where/why aggregations. Direct
    adaptation of nvsc_forecast.py's build_risk_table() - "category" stands
    in for "diagnosis"."""
    table = test.select(["month", "savivaldybe", "category", "count"]).rename({"count": "actual"}).with_columns(
        xgboost=pl.Series(xgb_pred),
        embedding_mlp=pl.Series(mlp_pred),
        regularized_mlp=pl.Series(reg_pred),
        tabnet=pl.Series(tabnet_pred),
    )

    if ft_pred is not None:
        table = table.with_columns(ft_transformer=pl.Series(ft_pred))
    return table


def plot_risk_breakdown(risk_table, granularity, top_n=RISK_TOP_N, out_path=None):
    """
    "When, where and why am I likely to need to call 112?" - aggregates the
    test-period actual event counts and all available models' predicted counts by
    calendar month ("when"), municipality ("where") and event category
    ("why"), and plots actual vs. each model's prediction as grouped bars.
    Municipality/category panels are restricted to the top `top_n` by actual
    volume (62 municipalities / up to 148 leaf categories would be unreadable
    in full). Same structure as nvsc_forecast.py's plot_risk_breakdown().
    """
    series = ["actual", "xgboost", "embedding_mlp", "regularized_mlp", "tabnet"]
    if "ft_transformer" in risk_table.columns:
        series.append("ft_transformer")
    colors = {
        "actual": "#111827", "xgboost": "#2563eb", "embedding_mlp": "#dc2626",
        "regularized_mlp": "#16a34a", "tabnet": "#9333ea", "ft_transformer": "#f59e0b",
    }
    labels = {
        "actual": "Actual", "xgboost": "XGBoost", "embedding_mlp": "Embedding MLP",
        "regularized_mlp": "Regularized MLP", "tabnet": "TabNet", "ft_transformer": "FT-Transformer",
    }

    def grouped_bar(ax, group_col, title, top_n=None, label_fn=str):
        agg = risk_table.group_by(group_col).agg([pl.col(s).sum().alias(s) for s in series])
        agg = agg.sort(group_col) if top_n is None else agg.sort("actual", descending=True).head(top_n)

        cats = [label_fn(v) for v in agg[group_col].to_list()]
        x = np.arange(len(cats))
        width = 0.8 / len(series)
        for i, s in enumerate(series):
            ax.bar(x + (i - (len(series) - 1) / 2) * width, agg[s].to_list(), width, color=colors[s], label=labels[s])
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    grouped_bar(axes[0], "month", "When: total events by calendar month", label_fn=lambda m: MONTH_NAMES[m - 1])
    grouped_bar(axes[1], "savivaldybe", f"Where: top {top_n} municipalities", top_n=top_n)
    grouped_bar(
        axes[2], "category", f"Why: top {top_n} event categories ({granularity})", top_n=top_n,
        label_fn=lambda c: c if len(c) <= 25 else c[:22] + "...",
    )
    axes[0].set_ylabel("total events (test period)")
    axes[0].legend(fontsize=8)
    fig.suptitle("BPC test period: when, where, and why do people call 112?")
    fig.tight_layout()

    out = Path(out_path or f"figures/risk/bpc_risk_breakdown_{granularity}.png").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out


# =============================================================================
# 8. MAIN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--granularity", choices=sorted(GRANULARITIES), default="category",
                        help="'category' = ~11 top-level event groups (default); "
                             "'leaf' = ~154 leaf event-type codes")
    args = parser.parse_args()
    label_col = GRANULARITIES[args.granularity]["label_col"]
    min_total = GRANULARITIES[args.granularity]["min_total"]
    print(f"Granularity: {args.granularity} (label_col={label_col}, min_total={min_total})")

    panel, categories, municipalities = load_panel(label_col=label_col, min_category_total=min_total)
    panel, muni_ids, cat_ids = add_features(panel, categories, municipalities, label_col=label_col)
    train, test = time_split(panel)

    y_test = test["count"].to_numpy().astype(float)

    print("\nTest-set results (naive baselines vs. models):")
    persistence_rmsle = report("yesterday-persistence", y_test, naive_persistence(test))
    report("series-historical-mean", y_test, naive_series_mean(train, test), persistence_rmsle)

    xgb_pred, _ = fit_xgboost(train, test)
    report("XGBoost (GBDT)", y_test, xgb_pred, persistence_rmsle)

    print("Training embedding MLP...")
    mlp_pred, _ = fit_embedding_mlp(train, test, muni_ids, cat_ids)
    report("Embedding MLP (NumPy)", y_test, mlp_pred, persistence_rmsle)

    print("Training regularized MLP (dropout + weight decay)...")
    reg_pred, _ = fit_regularized_mlp(train, test, muni_ids, cat_ids)
    report("Regularized MLP (NumPy)", y_test, reg_pred, persistence_rmsle)

    print("Training TabNet...")
    tabnet_pred, _ = fit_tabnet(train, test, muni_ids, cat_ids, granularity=args.granularity)
    report("TabNet", y_test, tabnet_pred, persistence_rmsle)

    print("Training FT-Transformer...")
    ft_pred, _ = fit_ft_transformer(train, test, muni_ids, cat_ids)
    report("FT-Transformer", y_test, ft_pred, persistence_rmsle)

    print("\nPlotting when/where/why risk breakdown...")
    risk_table = build_risk_table(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred)
    plot_risk_breakdown(risk_table, granularity=args.granularity)
