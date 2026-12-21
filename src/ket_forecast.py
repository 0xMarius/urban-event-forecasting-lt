"""
Traffic-offence forecasting: "how many citations will article A get next month?"
==============================================================================
Builds a monthly (article x month) panel from data/KetPazeidejas.csv (7.8M
per-offence rows, road-traffic offences under the administrative offences
code - see docs/notes/ket-forecasting.md), enriches it with per-article demographic
composition features (mean offender age, female share, foreign-citizen share),
then runs the same tabular-classical (XGBoost) vs. deep-learning (NumPy MLP
with a learned article embedding) ablation as src/notam_forecast.py and
src/bpc_forecast.py.

Unlike BPC's (municipality x category x month) panel, KetPazeidejas has no
location column at all (docs/notes/dataset-candidates.md), so there is only one
embeddable categorical axis here - article identity - making this panel
structurally closer to NOTAM's single zone-embedding than to BPC's dual one.

The "article" axis can be either the ~140 top-level offence articles
(`ank_straipsnis`, default) or the ~450 finer (article, part) combinations
(`ank_straipsnis` + `ank_straipsnio_dalis`) - see docs/notes/ket-forecasting.md for
why that split is worth comparing, same idea as bpc_forecast.py's
category/leaf granularities.

Besides the usual naive-baseline/GBDT/MLP metric comparison, this script also answers the
practical question the panel is built to ask - "when, why and who gets cited for road-traffic
offences?" - by aggregating the test-period actual counts and all available models' predictions by
calendar month / article / offender age bracket and plotting them side by side
(plot_risk_breakdown(), saved to ket_risk_breakdown_<granularity>.png). Adaptation of
nvsc_forecast.py's/bpc_forecast.py's plot_risk_breakdown(): since this panel has no location axis
at all (see above) there is no "where" to show, so "who" - the per-article mean_age demographic
profile already computed by load_article_profile(), binned into age brackets - stands in as the
third panel instead.

Run directly: `python src/ket_forecast.py` (article-level) or
`python src/ket_forecast.py --granularity part` (article+part level).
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

MIN_ARTICLE_TOTAL = 500  # keep articles with at least this many citations overall
MIN_PART_TOTAL = 500     # keep (article, part) labels with at least this many citations overall
ARTICLE_EMBED_DIM = 4    # widened automatically for the "part" granularity - see fit_embedding_mlp
RISK_TOP_N = 10           # how many articles to show in plot_risk_breakdown's "why" panel
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Age brackets for plot_risk_breakdown's "who" panel, applied to each article/part's mean_age
# profile feature (itself clamped to [MIN_PLAUSIBLE_AGE, MAX_PLAUSIBLE_AGE] by load_article_profile).
AGE_BRACKETS = [(0, 25, "<25"), (25, 35, "25-34"), (35, 45, "35-44"), (45, 55, "45-54"), (55, 999, "55+")]

MIN_PLAUSIBLE_AGE = 14   # amzius has a long tail of garbage values (-2, 0, 112, ...) - see
MAX_PLAUSIBLE_AGE = 100  # docs/notes/ket-forecasting.md; clamp the age profile to a plausible driving-age range.

# Which column(s) to group offences by, and how many citations a group needs
# to be kept, per granularity (see load_panel/load_article_profile/add_features).
GRANULARITIES = {
    "article": {"min_total": MIN_ARTICLE_TOTAL},
    "part": {"min_total": MIN_PART_TOTAL},
}

# Per-granularity TabNet hyperparameters, selected on validation (never test)
# by tune_tabnet.py - results in cache/tabnet_tuning.json. Both granularities
# converged on the same config.
TABNET_PARAMS = {
    "article": {"n_d": 8, "n_a": 8, "n_steps": 3, "gamma": 1.0},
    "part": {"n_d": 8, "n_a": 8, "n_steps": 3, "gamma": 1.0},
}


# =============================================================================
# 1. PANEL CONSTRUCTION  (one row per article x month)
# =============================================================================

def _label_expr(granularity):
    """`ank_straipsnis` alone ("article") or combined with `ank_straipsnio_dalis`
    ("part") - the latter splits e.g. "416 str." into its separate speeding-band
    sub-parts, the same "collapse vs. keep leaf detail" trade-off bpc_forecast.py
    makes with aukstesnis_ivykio_tipas vs. ivykio_tipo_kodas."""
    if granularity == "article":
        return pl.col("ank_straipsnis")
    return pl.col("ank_straipsnis") + pl.lit(" ") + pl.col("ank_straipsnio_dalis").fill_null("-")


def load_panel(path="data/KetPazeidejas.csv", granularity="article", min_total=MIN_ARTICLE_TOTAL):
    # Lazily aggregate straight to (label, month) counts - the raw file is ~7.8M
    # rows / ~2.8GB, so materializing it in full before grouping would be wasteful.
    cols = ["anr_uzregistruota", "ank_straipsnis"] + (
        ["ank_straipsnio_dalis"] if granularity == "part" else []
    )
    counts = (
        pl.scan_csv(path)
        .select(cols)
        .with_columns(label=_label_expr(granularity), ym=pl.col("anr_uzregistruota").str.slice(0, 7))
        .group_by(["label", "ym"])
        .agg(pl.len().alias("count"))
        .collect()
    )

    label_totals = counts.group_by("label").agg(pl.col("count").sum().alias("total"))
    keep_labels = sorted(label_totals.filter(pl.col("total") >= min_total)["label"].to_list())
    print(f"load_panel: {label_totals.shape[0]} distinct {granularity} labels, "
          f"keeping {len(keep_labels)} (>= {min_total} citations overall)")

    counts = counts.filter(pl.col("label").is_in(keep_labels)).with_columns(
        year=pl.col("ym").str.slice(0, 4).cast(pl.Int32),
        month_num=pl.col("ym").str.slice(5, 2).cast(pl.Int32),
    ).with_columns(period=pl.col("year") * 12 + pl.col("month_num"))

    period_min, period_max = counts["period"].min(), counts["period"].max()
    periods = pl.DataFrame({"period": list(range(period_min, period_max + 1))})

    grid = pl.DataFrame({"label": keep_labels}).join(periods, how="cross")
    panel = (
        grid.join(counts.select(["label", "period", "count"]), on=["label", "period"], how="left")
        .with_columns(pl.col("count").fill_null(0))
        .sort(["label", "period"])
    )

    # The last calendar month in the raw file is a partial scrape (only ~5k rows
    # vs. a ~70k/month median - the data was pulled mid-month, not a real
    # reporting outage, but the effect on lag/rolling features is the same
    # problem bpc_forecast.py's reporting-outage check guards against). Drop
    # any month whose system-wide total falls below 10% of the median instead
    # of treating a partial month as a genuine collapse in citations.
    period_totals = panel.group_by("period").agg(pl.col("count").sum().alias("total"))
    typical_total = period_totals["total"].median()
    bad_periods = period_totals.filter(pl.col("total") < 0.1 * typical_total)["period"].to_list()
    if bad_periods:
        print(f"load_panel: dropping {len(bad_periods)} incomplete/outage month(s) "
              f"(< 10% of typical total citations): {sorted(bad_periods)}")
        panel = panel.filter(~pl.col("period").is_in(bad_periods))

    print(f"load_panel: {len(keep_labels)} labels x {panel['period'].n_unique()} months = "
          f"{panel.shape[0]} rows, {int(panel['count'].sum())} total citations")
    return panel, keep_labels


# =============================================================================
# 2. PER-ARTICLE DEMOGRAPHIC PROFILE  (static features, not a per-row join)
# =============================================================================

def load_article_profile(path="data/KetPazeidejas.csv", granularity="article"):
    """
    Per-label composition of who gets cited: mean offender age (clamped to a
    plausible range - amzius has a small tail of garbage values like -2 or
    112, see docs/notes/ket-forecasting.md), female share, and foreign-citizen
    share. Attached as a static per-label prior, the same role the
    night/weekend/entropy features derived from IvykiuLaikas play in
    bpc_forecast.py.
    """
    cols = ["ank_straipsnis", "amzius", "lytis", "pilietybe"] + (
        ["ank_straipsnio_dalis"] if granularity == "part" else []
    )
    profile = (
        pl.scan_csv(path)
        .select(cols)
        .with_columns(label=_label_expr(granularity))
        .group_by("label")
        .agg(
            mean_age=pl.col("amzius")
            .filter(pl.col("amzius").is_between(MIN_PLAUSIBLE_AGE, MAX_PLAUSIBLE_AGE))
            .mean(),
            female_share=pl.col("lytis").filter(pl.col("lytis").is_in(["Vyras", "Moteris"])).eq("Moteris").mean(),
            foreign_share=pl.col("pilietybe").filter(pl.col("pilietybe").is_not_null()).ne("Lietuva").mean(),
        )
        .collect()
    )
    # Fall back to the overall mean for any label with too little demographic
    # data to estimate its own rate (shouldn't happen for the kept, >= min_total
    # labels, but keeps this safe if thresholds are loosened later).
    return profile.with_columns(
        pl.col("mean_age").fill_null(profile["mean_age"].mean()),
        pl.col("female_share").fill_null(profile["female_share"].mean()),
        pl.col("foreign_share").fill_null(profile["foreign_share"].mean()),
    )


# =============================================================================
# 3. FEATURE ENGINEERING  (calendar + causal lags, all computed per-label)
# =============================================================================

MAX_HORIZON = 12  # lag12 (same month last year) is only causal while horizon <= 12


def add_features(panel, labels, granularity="article", horizon=1):
    """
    horizon: how many periods ahead the target lies from the forecast origin
    (direct multi-horizon forecasting). All "recent" features - lags, rate3,
    total_lag1 - are taken as of origin t - horizon, so lag1 is "the latest
    value known at forecast time" (shift(horizon)), not literally the previous
    period. horizon=1 is the original one-step-ahead setup exactly.
    lag12 stays "same calendar month last year" (shift(12)), a seasonal anchor
    still known at the origin while horizon <= MAX_HORIZON. yoy_rate is the
    growth as of the origin: log1p(count[t-h]) - log1p(count[t-h-11]) - the same
    11-month gap as the original log1p(lag1) - log1p(lag12), so horizon=1 is unchanged.
    """
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be in 1..{MAX_HORIZON}, got {horizon}")
    h = horizon
    # Unlike BPC's ~20-month panel, this one spans 84 months after dropping the
    # partial final month - comfortably more than a full year, so (unlike
    # bpc_forecast.py) a year-over-year lag12 is worth including.
    panel = panel.with_columns(month=((pl.col("period") - 1) % 12 + 1))
    panel = panel.with_columns(
        lag1=pl.col("count").shift(h).over("label"),
        lag12=pl.col("count").shift(12).over("label"),
        lag_origin_yoy=pl.col("count").shift(h + 11).over("label"),
        rate3=pl.col("count").shift(h).over("label").rolling_mean(window_size=3),
    )

    # Explicit trend features - see docs/notes/ket-forecasting-trend-features.md. The
    # panel has a strong multi-year secular growth trend that the plain lag
    # features above only capture implicitly (as ever-larger raw magnitudes),
    # which the embedding MLP was found to extrapolate badly on. `trend` gives
    # every model a direct linear time index instead of making it infer growth
    # purely from magnitude. `yoy_rate` is a scale-invariant "lag1-normalized"
    # growth rate (this month vs. the same month a year ago): computed as a
    # *log*-ratio (log1p(lag1) - log1p(lag12)) rather than a plain lag1/lag12
    # division, because several labels are discontinued/introduced legal-code
    # provisions (e.g. "463 str. (iki 2022-08-01)") whose lag12 genuinely hits
    # 0 - a plain ratio blows up to the raw lag1 value (seen up to 130x) on
    # exactly those rows, which would just reintroduce the same kind of
    # unbounded-magnitude outlier this feature is meant to avoid.
    panel = panel.with_columns(
        trend=pl.col("period") - pl.col("period").min(),
        yoy_rate=pl.col("lag1").log1p() - pl.col("lag_origin_yoy").log1p(),
    ).drop("lag_origin_yoy")

    # Cross-series context: total citations system-wide last month (captures
    # months with e.g. enforcement-policy changes affecting every article).
    monthly_total = (
        panel.group_by("period")
        .agg(pl.col("count").sum().alias("total_count"))
        .sort("period")
        .with_columns(total_lag1=pl.col("total_count").shift(h))
        .select(["period", "total_lag1"])
    )
    panel = panel.join(monthly_total, on="period", how="left")
    panel = panel.join(load_article_profile(granularity=granularity), on="label", how="left")

    label_ids = {lb: i for i, lb in enumerate(labels)}
    panel = panel.with_columns(label_id=pl.col("label").replace_strict(label_ids).cast(pl.Int32))

    # Drops the first 12 months per label (lag12 warm-up).
    return panel.drop_nulls(), label_ids


FEATURE_COLS = ["month", "lag1", "lag12", "rate3", "total_lag1", "trend", "yoy_rate",
                "mean_age", "female_share", "foreign_share"]


# =============================================================================
# 4. METRICS + NAIVE BASELINES  (metrics and split: count_panel.py)
# =============================================================================

def naive_series_mean(train, test):
    """Predict each label's own historical mean monthly count."""
    means = train.group_by("label").agg(pl.col("count").mean().alias("mean_count"))
    overall_mean = train["count"].mean()
    pred = (
        test.select("label")
        .join(means, on="label", how="left")
        .with_columns(pl.col("mean_count").fill_null(overall_mean))["mean_count"]
        .to_numpy()
    )
    return pred


def report(name, y_true, y_pred, baseline_rmsle=None):
    m_mae, m_rmse, m_mape = mae(y_pred, y_true), rmse(y_pred, y_true), mape(y_pred, y_true)
    m_rmsle = rmsle(y_pred, y_true)
    skill = f"  skill(rmsle)={skill_score(m_rmsle, baseline_rmsle):+.3f}" if baseline_rmsle else ""
    print(f"  {name:<24} mae={m_mae:9.2f}  rmse={m_rmse:10.2f}  mape={m_mape:6.1f}%  rmsle={m_rmsle:.3f}{skill}")
    return m_rmsle


# =============================================================================
# 5. XGBOOST (GBDT) MODEL
# =============================================================================

def fit_xgboost(train, test):
    cols = FEATURE_COLS + ["label_id"]

    x_train = train.select(cols).to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    x_test = test.select(cols).to_numpy()

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=4,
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
    return fit_catboost_model(train, test, FEATURE_COLS, ["label_id"], "count", iterations=iterations)


# =============================================================================
# 6. NUMPY MLP WITH A LEARNED ARTICLE EMBEDDING  (deep-learning counterpart)
# =============================================================================

class EmbeddingMLPRegressor:
    """
    input = [label_embedding ; continuous features] -> hidden(ReLU) -> linear
    output, trained on log1p(count) with MSE. Same from-scratch NumPy style as
    notam_forecast.py's EmbeddingMLPClassifier -
    a single embedding table (like NOTAM's zone embedding) rather than
    bpc_forecast.py's two, since this panel has only one categorical axis.
    """

    def __init__(self, n_labels, n_continuous, embed_dim=ARTICLE_EMBED_DIM, n_hidden=32, lr=0.02, seed=42):
        rng = np.random.default_rng(offset_seed(seed))
        self.lr = lr
        self.embed_dim = embed_dim

        self.E = rng.normal(0.0, 0.1, size=(n_labels, embed_dim))

        n_in = embed_dim + n_continuous
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    def _forward(self, label_idx, x_cont):
        emb = self.E[label_idx]
        x = np.concatenate([emb, x_cont], axis=1)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)           # ReLU
        z2 = a1 @ self.W2 + self.b2         # linear output (log1p(count) scale)
        return x, z1, a1, z2

    def predict(self, label_idx, x_cont):
        _, _, _, z2 = self._forward(label_idx, x_cont)
        return z2.ravel()

    def fit(self, label_idx, x_cont, y, epochs=200, batch_size=256, print_every=50, seed=0):
        n = len(y)
        y = y.reshape(-1, 1)
        rng = np.random.default_rng(offset_seed(seed))

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            total_loss = 0.0

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                lb, xb, yb = label_idx[idx], x_cont[idx], y[idx]
                bsz = len(idx)

                x, z1, a1, z2 = self._forward(lb, xb)

                loss = np.mean((z2 - yb) ** 2)
                total_loss += loss * bsz

                d_z2 = (2.0 / bsz) * (z2 - yb)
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
                np.add.at(self.E, lb, -self.lr * d_emb)

            if print_every and epoch % print_every == 0:
                print(f"  epoch {epoch:>4} | avg train MSE (log1p scale) = {total_loss / n:.4f}")


def fit_embedding_mlp(train, test, label_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    l_train, l_test = train["label_id"].to_numpy(), test["label_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Widen the embedding when there are many more labels to represent (~87
    # article+part combinations vs. ~31 bare articles) - 4 dims is plenty for
    # ~30 labels but would bottleneck ~90, same reasoning as bpc_forecast.py's
    # cat_embed_dim widening for its leaf granularity.
    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8

    model = EmbeddingMLPRegressor(n_labels=len(label_ids), n_continuous=len(cont_cols), embed_dim=embed_dim)
    model.fit(l_train, x_train, y_train)
    y_pred = np.expm1(model.predict(l_test, x_test))
    return np.clip(y_pred, 0, None), model


# =============================================================================
# 6b. REGULARIZED EMBEDDING MLP  (dropout + weight decay - see regularized_mlp.py)
# =============================================================================

def fit_regularized_mlp(train, test, label_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    l_train, l_test = train["label_id"].to_numpy(), test["label_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Same embedding-width widening rule as fit_embedding_mlp above.
    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8

    model = RegularizedEmbeddingMLP(
        embed_sizes=[(len(label_ids), embed_dim)], n_continuous=len(cont_cols),
    )
    model.fit([l_train], x_train, y_train)
    y_pred = np.expm1(model.predict([l_test], x_test))
    return np.clip(y_pred, 0, None), model


# =============================================================================
# 6c. TABNET  (see tabnet_model.py)
# =============================================================================

def fit_tabnet(train, test, label_ids, params=None, granularity=None, cont_cols=FEATURE_COLS):
    if params is None:
        # "article" mirrors the __main__ default granularity.
        params = TABNET_PARAMS.get(granularity or "article", {})

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train_cont = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test_cont = (test.select(cont_cols).to_numpy() - mu) / sigma
    l_train = train["label_id"].to_numpy().reshape(-1, 1)
    l_test = test["label_id"].to_numpy().reshape(-1, 1)

    x_train = np.concatenate([x_train_cont, l_train], axis=1).astype(np.float32)
    x_test = np.concatenate([x_test_cont, l_test], axis=1).astype(np.float32)
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Same embedding-width widening rule as fit_embedding_mlp above.
    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8

    y_pred, model = train_tabnet(
        x_train, y_train, x_test,
        cat_idxs=[len(cont_cols)], cat_dims=[len(label_ids)], cat_emb_dim=[embed_dim],
        task="regression", train_times=train["period"].to_numpy(),
        params=params,
    )
    return np.clip(np.expm1(y_pred), 0, None), model


def fit_ft_transformer(train, test, label_ids):
    """Fit FT-Transformer using raw features and chronological validation."""
    cat_cols = ['label_id']
    y_train = train["count"].to_numpy().astype(float)
    y_train = np.log1p(y_train)
    prediction, model = train_ft_transformer(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(label_ids)],
        task="regression", train_times=train["period"].to_numpy(),
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError("FT-Transformer count predictions overflowed")
    return np.clip(counts, 0, None), model


ARCH_NAMES = {"tabm": "TabM", "mlp-plr": "MLP-PLR"}


def _fit_tabm_family(train, test, label_ids, arch):
    """Fit TabM or MLP-PLR on raw features and chronological validation."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabm_model import train_tabm
    else:
        from tabm_model import train_tabm
    cat_cols = ['label_id']
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    prediction, model = train_tabm(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(label_ids)], task="regression", train_times=train["period"].to_numpy(), arch=arch,
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError(f"{ARCH_NAMES[arch]} count predictions overflowed")
    return np.clip(counts, 0, None), model


def fit_tabm(train, test, label_ids):
    """Fit TabM on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, label_ids, "tabm")


def fit_mlp_plr(train, test, label_ids):
    """Fit MLP-PLR on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, label_ids, "mlp-plr")


def fit_tabpfn(train, test, label_ids, version="v2.5"):
    """Fit TabPFN (version "v2.5" = method "TabPFN", "v3.5" = "TabPFN-3.5") on the same inputs
    as fit_ft_transformer (context-subsampled by period)."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabpfn_model import train_tabpfn
    else:
        from tabpfn_model import train_tabpfn
    cat_cols = ['label_id']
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
# 7. RISK BREAKDOWN  ("when, why and who gets cited for road-traffic offences?")
# =============================================================================

def age_bracket_expr(col="mean_age"):
    """Buckets a continuous mean_age profile feature into AGE_BRACKETS labels,
    for plot_risk_breakdown()'s "who" panel - there's no per-citation age in
    this panel (only the per-article/part mean), so individual offenders
    can't be grouped directly; the article's own typical-offender age bracket
    stands in instead."""
    expr = pl.lit(AGE_BRACKETS[-1][2])
    for lo, hi, name in reversed(AGE_BRACKETS[:-1]):
        expr = pl.when(pl.col(col) < hi).then(pl.lit(name)).otherwise(expr)
    return expr


def build_risk_table(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred=None):
    """Attaches each model's test-period predicted counts, alongside the
    actual count, to the test panel's month/label/age-bracket columns - the
    input to plot_risk_breakdown()'s when/why/who aggregations. Adaptation of
    nvsc_forecast.py's/bpc_forecast.py's build_risk_table(); "age_bracket"
    (from mean_age) stands in for the municipality axis those panels have and
    this one doesn't (see module docstring)."""
    table = (
        test.select(["month", "label", "mean_age", "count"])
        .rename({"count": "actual"})
        .with_columns(age_bracket=age_bracket_expr())
        .with_columns(
            xgboost=pl.Series(xgb_pred),
            embedding_mlp=pl.Series(mlp_pred),
            regularized_mlp=pl.Series(reg_pred),
            tabnet=pl.Series(tabnet_pred),
        )
    )

    if ft_pred is not None:
        table = table.with_columns(ft_transformer=pl.Series(ft_pred))
    return table


def plot_risk_breakdown(risk_table, granularity, top_n=RISK_TOP_N, out_path=None):
    """
    "When, why and who gets cited for road-traffic offences?" - aggregates
    the test-period actual citation counts and all available models' predicted
    counts by calendar month ("when"), offence article ("why") and the
    typical-offender age bracket of that article ("who"), and plots actual
    vs. each model's prediction as grouped bars. The article panel is
    restricted to the top `top_n` by actual volume (~30-90 labels would be
    unreadable in full); age brackets are few enough to show all of them.
    Same structure as nvsc_forecast.py's/bpc_forecast.py's plot_risk_breakdown().
    """
    series = ["actual", "xgboost", "embedding_mlp", "regularized_mlp", "tabnet"]
    if "ft_transformer" in risk_table.columns:
        series.append("ft_transformer")
    colors = {
        "actual": "#111827", "xgboost": "#2563eb", "embedding_mlp": "#dc2626",
        "regularized_mlp": "#16a34a", "tabnet": "#9333ea", "ft_transformer": "#f59e0b",
    }
    labels_ = {
        "actual": "Actual", "xgboost": "XGBoost", "embedding_mlp": "Embedding MLP",
        "regularized_mlp": "Regularized MLP", "tabnet": "TabNet", "ft_transformer": "FT-Transformer",
    }
    age_order = [name for _, _, name in AGE_BRACKETS]

    def grouped_bar(ax, group_col, title, top_n=None, order=None, label_fn=str):
        agg = risk_table.group_by(group_col).agg([pl.col(s).sum().alias(s) for s in series])
        if order is not None:
            agg = agg.sort(pl.col(group_col).replace_strict({v: i for i, v in enumerate(order)}))
        elif top_n is None:
            agg = agg.sort(group_col)
        else:
            agg = agg.sort("actual", descending=True).head(top_n)

        cats = [label_fn(v) for v in agg[group_col].to_list()]
        x = np.arange(len(cats))
        width = 0.8 / len(series)
        for i, s in enumerate(series):
            ax.bar(x + (i - (len(series) - 1) / 2) * width, agg[s].to_list(), width, color=colors[s], label=labels_[s])
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    grouped_bar(axes[0], "month", "When: total citations by calendar month", label_fn=lambda m: MONTH_NAMES[m - 1])
    grouped_bar(axes[1], "label", f"Why: top {top_n} articles ({granularity})", top_n=top_n)
    grouped_bar(axes[2], "age_bracket", "Who: typical offender age bracket", order=age_order)
    axes[0].set_ylabel("total citations (test period)")
    axes[0].legend(fontsize=8)
    fig.suptitle("KET test period: when, why, and who gets cited for road-traffic offences?")
    fig.tight_layout()

    out = Path(out_path or f"figures/risk/ket_risk_breakdown_{granularity}.png").resolve()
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
    parser.add_argument("--granularity", choices=sorted(GRANULARITIES), default="article",
                        help="'article' = ~140 top-level offence articles (default); "
                             "'part' = ~450 (article, part) sub-combinations")
    args = parser.parse_args()
    min_total = GRANULARITIES[args.granularity]["min_total"]
    print(f"Granularity: {args.granularity} (min_total={min_total})")

    panel, labels = load_panel(granularity=args.granularity, min_total=min_total)
    panel, label_ids = add_features(panel, labels, granularity=args.granularity)
    train, test = time_split(panel)

    y_test = test["count"].to_numpy().astype(float)

    print("\nTest-set results (naive baselines vs. models):")
    persistence_rmsle = report("last-month-persistence", y_test, naive_persistence(test))
    report("series-historical-mean", y_test, naive_series_mean(train, test), persistence_rmsle)

    xgb_pred, _ = fit_xgboost(train, test)
    report("XGBoost (GBDT)", y_test, xgb_pred, persistence_rmsle)

    print("Training embedding MLP...")
    mlp_pred, _ = fit_embedding_mlp(train, test, label_ids)
    report("Embedding MLP (NumPy)", y_test, mlp_pred, persistence_rmsle)

    print("Training regularized MLP (dropout + weight decay)...")
    reg_pred, _ = fit_regularized_mlp(train, test, label_ids)
    report("Regularized MLP (NumPy)", y_test, reg_pred, persistence_rmsle)

    print("Training TabNet...")
    tabnet_pred, _ = fit_tabnet(train, test, label_ids, granularity=args.granularity)
    report("TabNet", y_test, tabnet_pred, persistence_rmsle)

    print("Training FT-Transformer...")
    ft_pred, _ = fit_ft_transformer(train, test, label_ids)
    report("FT-Transformer", y_test, ft_pred, persistence_rmsle)

    print("\nPlotting when/why/who risk breakdown...")
    risk_table = build_risk_table(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred)
    plot_risk_breakdown(risk_table, granularity=args.granularity)
