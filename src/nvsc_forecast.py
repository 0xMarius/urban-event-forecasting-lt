"""
NVSC infectious-disease forecasting: "how many <diagnosis> cases will municipality M report
next month?"
==============================================================================
Builds a (municipality x diagnosis x month) panel from data/NVSC.csv
(gov/nvsc/uzkreciamos_ligos/atvejai/Bendrieji), the direct structural analog of
bpc_forecast.py's (municipality x category x month) panel - same dual-embedding shape,
same classical-GBDT vs. deep-MLP-with-embeddings ablation.

Two things make this panel different from BPC's, and are worth calling out explicitly:
  - It's much longer (2010-2026, ~190 months vs. BPC's ~20) and less top-heavy (top-2
    diagnoses are ~18% of all cases vs. KET's single article at ~46%).
  - Seasonality is extremely strong and disease-specific (tick-borne encephalitis is close to
    zero Nov-Mar and almost all cases fall in May-Oct; Lyme disease follows the same tick
    season more gradually; rotavirus peaks in late winter/spring; salmonella peaks in summer) -
    see docs/notes/nvsc-forecasting.md. `add_seasonal_profile()` makes this an explicit per-diagnosis
    feature rather than relying on the models to rediscover it from sparse per-cell counts.

`susirgimo_atveju_skaicius` ("number of cases") is a genuine count column, not always 1 (mean
~5, median 2, max 2192 in a single row) - rows must be summed by that column, not counted, to
get real case totals (the same lesson as BPC's `ivykiu_skaicius`).

Besides the usual naive-baseline/GBDT/MLP metric comparison, this script also answers the
practical question the panel is built to ask - "when, where and with what am I likely to get
sick?" - by aggregating the test-period actual counts and all available models' predictions by
calendar month / municipality / diagnosis and plotting them side by side
(plot_risk_breakdown(), saved to nvsc_risk_breakdown.png).

Run directly: `python src/nvsc_forecast.py`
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
    from .prediction_cache import load_predictions, save_predictions
    from .regularized_mlp import RegularizedEmbeddingMLP
    from .tabnet_model import train_tabnet
    from .ft_transformer_model import train_ft_transformer
else:  # direct execution: python src/<dataset>_forecast.py
    from seeding import XGB_N_JOBS, offset_seed
    from catboost_model import fit_catboost_model
    from count_panel import (  # some names are re-exported for main.py and the weather scripts
        mae, mape, naive_persistence, rmse, rmsle, skill_score, split_point, time_split,  # noqa: F401
    )
    from prediction_cache import load_predictions, save_predictions
    from regularized_mlp import RegularizedEmbeddingMLP
    from tabnet_model import train_tabnet
    from ft_transformer_model import train_ft_transformer

MIN_DIAGNOSIS_TOTAL = 500  # keep diagnoses with at least this many reported cases overall
MIN_YEAR = 2010            # pre-2010 rows are sparse/garbage (includes a stray 1843 date)
MUNI_EMBED_DIM = 4
DIAG_EMBED_DIM = 8         # ~50+ kept diagnoses - same scale as bpc_forecast.py's leaf granularity
RISK_TOP_N = 10            # how many municipalities/diagnoses to show in plot_risk_breakdown's "where"/"with what" panels
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# =============================================================================
# 1. PANEL CONSTRUCTION  (one row per municipality x diagnosis x month)
# =============================================================================

def load_panel(path="data/NVSC.csv", min_diagnosis_total=MIN_DIAGNOSIS_TOTAL, min_year=MIN_YEAR):
    df = pl.read_csv(
        path,
        columns=["miestas", "galutine_diagnoze", "susirgimo_pranesimo_arba_mirties_data", "susirgimo_atveju_skaicius"],
        null_values=["<NA>", "NaN"],
    ).drop_nulls(["miestas", "galutine_diagnoze", "susirgimo_pranesimo_arba_mirties_data", "susirgimo_atveju_skaicius"])

    # susirgimo_pranesimo_arba_mirties_data is always the 1st of a month (month-only
    # granularity, like KET's anr_uzregistruota) - not a real daily date.
    df = (
        df.with_columns(date=pl.col("susirgimo_pranesimo_arba_mirties_data").str.to_date(strict=False))
        .drop_nulls("date")
        .filter(pl.col("date").dt.year() >= min_year)
        .with_columns(period=pl.col("date").dt.year() * 12 + pl.col("date").dt.month())
        .rename({"miestas": "savivaldybe", "galutine_diagnoze": "diagnosis"})
    )

    diag_totals = df.group_by("diagnosis").agg(pl.col("susirgimo_atveju_skaicius").sum().alias("total"))
    keep_diagnoses = sorted(diag_totals.filter(pl.col("total") >= min_diagnosis_total)["diagnosis"].to_list())
    print(f"load_panel: {diag_totals.shape[0]} distinct diagnoses, keeping {len(keep_diagnoses)} "
          f"(>= {min_diagnosis_total} reported cases overall)")

    df = df.filter(pl.col("diagnosis").is_in(keep_diagnoses))
    counts = df.group_by(["savivaldybe", "diagnosis", "period"]).agg(
        pl.col("susirgimo_atveju_skaicius").sum().alias("count")
    )

    municipalities = sorted(counts["savivaldybe"].unique().to_list())
    period_min, period_max = counts["period"].min(), counts["period"].max()
    periods = pl.DataFrame({"period": list(range(period_min, period_max + 1))})

    grid = (
        pl.DataFrame({"savivaldybe": municipalities})
        .join(pl.DataFrame({"diagnosis": keep_diagnoses}), how="cross")
        .join(periods, how="cross")
    )
    panel = (
        grid.join(counts, on=["savivaldybe", "diagnosis", "period"], how="left")
        .with_columns(pl.col("count").fill_null(0))
        .sort(["savivaldybe", "diagnosis", "period"])
    )

    # Unlike BPC/KET's reporting-outage/partial-scrape drops (data artifacts), the 2020-2021
    # COVID-era dip here (down to ~35-48% of the stable 2010-2019 baseline, see
    # docs/notes/nvsc-forecasting.md) is a real epidemiological effect - less social contact meant
    # genuinely fewer communicable-disease cases - and is deliberately NOT dropped: it's signal,
    # not corrupted data. The same "< 10% of typical month" check as the other scripts is still
    # applied, but here it only catches the still-incomplete most-recent month(s): infectious-
    # disease case confirmation and reporting lags real onset by weeks, so the tail of the series
    # is genuinely under-reported, not just lower.
    period_totals = panel.group_by("period").agg(pl.col("count").sum().alias("total"))
    typical_total = period_totals["total"].median()
    bad_periods = period_totals.filter(pl.col("total") < 0.1 * typical_total)["period"].to_list()
    if bad_periods:
        print(f"load_panel: dropping {len(bad_periods)} likely-incomplete recent month(s) "
              f"(< 10% of typical total cases): {sorted(bad_periods)}")
        panel = panel.filter(~pl.col("period").is_in(bad_periods))

    print(f"load_panel: {len(municipalities)} municipalities x {len(keep_diagnoses)} diagnoses x "
          f"{panel['period'].n_unique()} months = {panel.shape[0]} rows, {int(panel['count'].sum())} total cases")
    return panel, keep_diagnoses, municipalities


# =============================================================================
# 2. FEATURE ENGINEERING  (calendar + causal lags, all computed per-series)
# =============================================================================

MAX_HORIZON = 12  # lag12 (same month last year) is only causal while horizon <= 12


def add_features(panel, diagnoses, municipalities, horizon=1):
    """
    horizon: how many periods ahead the target lies from the forecast origin
    (direct multi-horizon forecasting). All "recent" features - lag1, lag2,
    rate3, total_lag1 - are taken as of origin t - horizon, so lag1 is "the
    latest value known at forecast time" (shift(horizon)), not literally the
    previous period. horizon=1 is the original one-step-ahead setup exactly.
    lag12 stays "same calendar month last year" (shift(12)), a seasonal anchor
    that is still known at the origin as long as horizon <= MAX_HORIZON.
    """
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be in 1..{MAX_HORIZON}, got {horizon}")
    h = horizon
    panel = panel.with_columns(month=((pl.col("period") - 1) % 12 + 1))
    panel = panel.with_columns(
        lag1=pl.col("count").shift(h).over(["savivaldybe", "diagnosis"]),
        lag2=pl.col("count").shift(h + 1).over(["savivaldybe", "diagnosis"]),
        # ~16 years of history comfortably supports a year-over-year lag (unlike BPC's ~20-month
        # panel, which deliberately excludes lag12) - and given how seasonal these diagnoses are
        # (see module docstring), "same month last year" should be a strong signal on its own.
        lag12=pl.col("count").shift(12).over(["savivaldybe", "diagnosis"]),
        rate3=pl.col("count").shift(h).over(["savivaldybe", "diagnosis"]).rolling_mean(window_size=3),
    )

    # Cross-series context: total cases system-wide last month (captures nationwide outbreak/
    # dip months, e.g. the COVID-era dip, the same role "total_lag1"/"total_active_lag1" play
    # in bpc_forecast.py/notam_forecast.py).
    monthly_total = (
        panel.group_by("period")
        .agg(pl.col("count").sum().alias("total_count"))
        .sort("period")
        .with_columns(total_lag1=pl.col("total_count").shift(h))
        .select(["period", "total_lag1"])
    )
    panel = panel.join(monthly_total, on="period", how="left")

    muni_ids = {m: i for i, m in enumerate(municipalities)}
    diag_ids = {d: i for i, d in enumerate(diagnoses)}
    panel = panel.with_columns(
        muni_id=pl.col("savivaldybe").replace_strict(muni_ids).cast(pl.Int32),
        diag_id=pl.col("diagnosis").replace_strict(diag_ids).cast(pl.Int32),
    )

    # Drops the first 12 months per series (lag12 warm-up).
    return panel.drop_nulls(["lag1", "lag2", "lag12", "rate3", "total_lag1"]), muni_ids, diag_ids


def add_seasonal_profile(train, test):
    """
    Each diagnosis's own national month-of-year share of cases, estimated from the train period
    only and attached as a causal prior feature to both splits - "is this calendar month
    typically a big or small month for this diagnosis nationally" - the same role IvykiuLaikas's
    night/weekend/entropy features play in bpc_forecast.py. Computed from train only (unlike
    bpc_forecast.py's prior, which comes from a wholly separate table not windowed to train/test
    at all) since here the prior is derived from this same panel's own history, and a diagnosis's
    seasonal shape is exactly the kind of thing worth making explicit given how strong and
    disease-specific it is here (see module docstring).
    """
    # A kept diagnosis can still have zero cases within the train window specifically (e.g. a
    # recently-emerging code whose cases are concentrated in the test period) - clip diag_total
    # to >= 1 so that shows up as a clean 0 share instead of a 0/0 NaN that fill_null can't catch
    # (NaN is a real float value, not a polars null).
    totals = train.group_by("diagnosis").agg(pl.col("count").sum().alias("diag_total"))
    by_month = (
        train.group_by(["diagnosis", "month"])
        .agg(pl.col("count").sum().alias("diag_month_total"))
        .join(totals, on="diagnosis")
        .with_columns(diag_month_share=pl.col("diag_month_total") / pl.col("diag_total").clip(lower_bound=1))
        .select(["diagnosis", "month", "diag_month_share"])
    )
    fallback = 1.0 / 12.0
    train = train.join(by_month, on=["diagnosis", "month"], how="left").with_columns(
        pl.col("diag_month_share").fill_null(fallback)
    )
    test = test.join(by_month, on=["diagnosis", "month"], how="left").with_columns(
        pl.col("diag_month_share").fill_null(fallback)
    )
    return train, test


FEATURE_COLS = ["month", "lag1", "lag2", "lag12", "rate3", "total_lag1", "diag_month_share"]
# Count-valued features that fit_tabnet log1p()s before standardizing (see
# _tabnet_features). `month` is calendar, `diag_month_share` is already a
# bounded share - neither needs it.
LOG_FEATURE_COLS = ["lag1", "lag2", "lag12", "rate3", "total_lag1"]


# =============================================================================
# 3. METRICS + NAIVE BASELINES  (metrics and split: count_panel.py)
# =============================================================================

def naive_seasonal(test):
    """Predict this month = the same calendar month last year, for this same (municipality,
    diagnosis) - a seasonal-persistence baseline specifically motivated by how strongly
    seasonal these diagnoses are (see module docstring)."""
    return test["lag12"].to_numpy().astype(float)


def naive_series_mean(train, test):
    """Predict each (municipality, diagnosis) series' own historical mean count."""
    means = train.group_by(["savivaldybe", "diagnosis"]).agg(pl.col("count").mean().alias("mean_count"))
    overall_mean = train["count"].mean()
    pred = (
        test.select(["savivaldybe", "diagnosis"])
        .join(means, on=["savivaldybe", "diagnosis"], how="left")
        .with_columns(pl.col("mean_count").fill_null(overall_mean))["mean_count"]
        .to_numpy()
    )
    return pred


def report(name, y_true, y_pred, baseline_rmsle=None):
    m_mae, m_rmse, m_mape = mae(y_pred, y_true), rmse(y_pred, y_true), mape(y_pred, y_true)
    m_rmsle = rmsle(y_pred, y_true)
    skill = f"  skill(rmsle)={skill_score(m_rmsle, baseline_rmsle):+.3f}" if baseline_rmsle else ""
    print(f"  {name:<24} mae={m_mae:8.2f}  rmse={m_rmse:9.2f}  mape={m_mape:6.1f}%  rmsle={m_rmsle:.3f}{skill}")
    return m_rmsle


# =============================================================================
# 4. XGBOOST (GBDT) MODEL
# =============================================================================

def fit_xgboost(train, test):
    cols = FEATURE_COLS + ["muni_id", "diag_id"]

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
    return fit_catboost_model(train, test, FEATURE_COLS, ["muni_id", "diag_id"], "count", iterations=iterations)


# =============================================================================
# 5. NUMPY MLP WITH MUNICIPALITY + DIAGNOSIS EMBEDDINGS  (deep-learning counterpart)
# =============================================================================

class DualEmbeddingMLPRegressor:
    """
    input = [municipality_embedding ; diagnosis_embedding ; continuous features]
    -> hidden(ReLU) -> linear output, trained on log1p(count) with MSE. Same from-scratch NumPy
    style as bpc_forecast.py's DualEmbeddingMLPRegressor (same
    two-embedding-table architecture, just municipality x diagnosis here instead of
    municipality x event-category).
    """

    def __init__(self, n_municipalities, n_diagnoses, n_continuous,
                 muni_embed_dim=MUNI_EMBED_DIM, diag_embed_dim=DIAG_EMBED_DIM,
                 n_hidden=32, lr=0.02, seed=42):
        rng = np.random.default_rng(offset_seed(seed))
        self.lr = lr
        self.muni_embed_dim = muni_embed_dim
        self.diag_embed_dim = diag_embed_dim

        self.E_muni = rng.normal(0.0, 0.1, size=(n_municipalities, muni_embed_dim))
        self.E_diag = rng.normal(0.0, 0.1, size=(n_diagnoses, diag_embed_dim))

        n_in = muni_embed_dim + diag_embed_dim + n_continuous
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    def _forward(self, muni_idx, diag_idx, x_cont):
        emb = np.concatenate([self.E_muni[muni_idx], self.E_diag[diag_idx]], axis=1)
        x = np.concatenate([emb, x_cont], axis=1)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)          # ReLU
        z2 = a1 @ self.W2 + self.b2        # linear output (log1p(count) scale)
        return x, z1, a1, z2

    def predict(self, muni_idx, diag_idx, x_cont):
        _, _, _, z2 = self._forward(muni_idx, diag_idx, x_cont)
        return z2.ravel()

    def fit(self, muni_idx, diag_idx, x_cont, y, epochs=200, batch_size=256, print_every=50, seed=0):
        n = len(y)
        y = y.reshape(-1, 1)
        emb_dim = self.muni_embed_dim + self.diag_embed_dim
        rng = np.random.default_rng(offset_seed(seed))

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n)
            total_loss = 0.0

            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                mb, db, xb, yb = muni_idx[idx], diag_idx[idx], x_cont[idx], y[idx]
                bsz = len(idx)

                x, z1, a1, z2 = self._forward(mb, db, xb)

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
                d_emb_diag = d_emb[:, self.muni_embed_dim :]

                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                np.add.at(self.E_muni, mb, -self.lr * d_emb_muni)
                np.add.at(self.E_diag, db, -self.lr * d_emb_diag)

            if print_every and epoch % print_every == 0:
                print(f"  epoch {epoch:>4} | avg train MSE (log1p scale) = {total_loss / n:.4f}")


def fit_embedding_mlp(train, test, muni_ids, diag_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, d_train = train["muni_id"].to_numpy(), train["diag_id"].to_numpy()
    m_test, d_test = test["muni_id"].to_numpy(), test["diag_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    model = DualEmbeddingMLPRegressor(n_municipalities=len(muni_ids), n_diagnoses=len(diag_ids), n_continuous=len(cont_cols))
    model.fit(m_train, d_train, x_train, y_train)
    y_pred = np.expm1(model.predict(m_test, d_test, x_test))
    return np.clip(y_pred, 0, None), model


# =============================================================================
# 5b. REGULARIZED EMBEDDING MLP  (dropout + weight decay - see regularized_mlp.py)
# =============================================================================

def fit_regularized_mlp(train, test, muni_ids, diag_ids):
    cont_cols = FEATURE_COLS

    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, d_train = train["muni_id"].to_numpy(), train["diag_id"].to_numpy()
    m_test, d_test = test["muni_id"].to_numpy(), test["diag_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    model = RegularizedEmbeddingMLP(
        embed_sizes=[(len(muni_ids), MUNI_EMBED_DIM), (len(diag_ids), DIAG_EMBED_DIM)],
        n_continuous=len(cont_cols),
    )
    model.fit([m_train, d_train], x_train, y_train)
    y_pred = np.expm1(model.predict([m_test, d_test], x_test))
    return np.clip(y_pred, 0, None), model


# =============================================================================
# 5c. TABNET  (see tabnet_model.py)
# =============================================================================

def _tabnet_features(train, test, cont_cols=FEATURE_COLS):
    """Feature assembly for fit_tabnet: log1p the count-valued lag/total columns
    first, then standardize against train statistics and append raw muni_id/
    diag_id as trailing categorical columns. Only LOG_FEATURE_COLS are log1p'd,
    so extra continuous columns (e.g. weather) are just standardized.

    The log step matters here specifically: raw lag/total_lag1 counts reach
    ~1e3-1e4 on the biggest (Vilnius, common-diagnosis) series, and linear
    standardization turns those into z-scores of tens that TabNet's unbounded
    output extrapolates into ~1e13 predicted counts on exactly those rows.
    """
    x_train_raw = train.select(cont_cols).to_numpy().astype(np.float64)
    x_test_raw = test.select(cont_cols).to_numpy().astype(np.float64)
    log_idx = [i for i, c in enumerate(cont_cols) if c in LOG_FEATURE_COLS]
    x_train_raw[:, log_idx] = np.log1p(x_train_raw[:, log_idx])
    x_test_raw[:, log_idx] = np.log1p(x_test_raw[:, log_idx])

    mu = x_train_raw.mean(axis=0)
    sigma = x_train_raw.std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train_cont = (x_train_raw - mu) / sigma
    x_test_cont = (x_test_raw - mu) / sigma
    m_train, d_train = train["muni_id"].to_numpy().reshape(-1, 1), train["diag_id"].to_numpy().reshape(-1, 1)
    m_test, d_test = test["muni_id"].to_numpy().reshape(-1, 1), test["diag_id"].to_numpy().reshape(-1, 1)

    x_train = np.concatenate([x_train_cont, m_train, d_train], axis=1).astype(np.float32)
    x_test = np.concatenate([x_test_cont, m_test, d_test], axis=1).astype(np.float32)
    return x_train, x_test


# TabNet hyperparameters selected on validation (never test) by tune_tabnet.py -
# results in cache/tabnet_tuning.json (winning validation rmse).
TABNET_PARAMS = {"n_d": 8, "n_a": 8, "n_steps": 3, "gamma": 1.0}


def fit_tabnet(train, test, muni_ids, diag_ids, params=None, cont_cols=FEATURE_COLS):
    if params is None:
        params = TABNET_PARAMS
    x_train, x_test = _tabnet_features(train, test, cont_cols)
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    y_pred, model = train_tabnet(
        x_train, y_train, x_test,
        cat_idxs=[len(cont_cols), len(cont_cols) + 1],
        cat_dims=[len(muni_ids), len(diag_ids)],
        cat_emb_dim=[MUNI_EMBED_DIM, DIAG_EMBED_DIM],
        task="regression", train_times=train["period"].to_numpy(),
        params=params,
    )
    return np.clip(np.expm1(y_pred), 0, None), model


def fit_ft_transformer(train, test, muni_ids, diag_ids):
    """Fit FT-Transformer using raw features and chronological validation."""
    cat_cols = ['muni_id', 'diag_id']
    y_train = train["count"].to_numpy().astype(float)
    y_train = np.log1p(y_train)
    prediction, model = train_ft_transformer(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(muni_ids), len(diag_ids)],
        task="regression", train_times=train["period"].to_numpy(),
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError("FT-Transformer count predictions overflowed")
    return np.clip(counts, 0, None), model


ARCH_NAMES = {"tabm": "TabM", "mlp-plr": "MLP-PLR"}


def _fit_tabm_family(train, test, muni_ids, diag_ids, arch):
    """Fit TabM or MLP-PLR on raw features and chronological validation."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabm_model import train_tabm
    else:
        from tabm_model import train_tabm
    cat_cols = ['muni_id', 'diag_id']
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    prediction, model = train_tabm(
        train.select(FEATURE_COLS).to_numpy(), y_train, test.select(FEATURE_COLS).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(muni_ids), len(diag_ids)], task="regression", train_times=train["period"].to_numpy(), arch=arch,
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError(f"{ARCH_NAMES[arch]} count predictions overflowed")
    return np.clip(counts, 0, None), model


def fit_tabm(train, test, muni_ids, diag_ids):
    """Fit TabM on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, muni_ids, diag_ids, "tabm")


def fit_mlp_plr(train, test, muni_ids, diag_ids):
    """Fit MLP-PLR on the same inputs as fit_ft_transformer."""
    return _fit_tabm_family(train, test, muni_ids, diag_ids, "mlp-plr")


# TabPFN-3.5 context cap for NVSC, in rows of the most recent periods (~21 of 150 months).
# The full ~690k-row history does not fit a 24 GB GPU; 128k BPC rows used ~19 GB. TabPFN-2.5
# keeps its own 50,000-row cap and TabPFN-4 (hosted) takes the full history.
TABPFN_35_MAX_CONTEXT = 120_000


def fit_tabpfn(train, test, muni_ids, diag_ids, version="v2.5"):
    """Fit TabPFN (version "v2.5" = method "TabPFN", "v3.5" = "TabPFN-3.5") on the same inputs
    as fit_ft_transformer (context-subsampled by period; v3.5 capped at TABPFN_35_MAX_CONTEXT)."""
    if __package__:  # imported lazily so the module works without the extra-models dependencies
        from .tabpfn_model import train_tabpfn
    else:
        from tabpfn_model import train_tabpfn
    cat_cols = ['muni_id', 'diag_id']
    x_train = np.concatenate([train.select(FEATURE_COLS).to_numpy(), train.select(cat_cols).to_numpy()], axis=1)
    x_test = np.concatenate([test.select(FEATURE_COLS).to_numpy(), test.select(cat_cols).to_numpy()], axis=1)
    cat_idxs = list(range(len(FEATURE_COLS), len(FEATURE_COLS) + len(cat_cols)))
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    prediction, model = train_tabpfn(
        x_train, y_train, x_test, cat_idxs, task="regression", train_times=train["period"].to_numpy(), version=version,
        max_context=TABPFN_35_MAX_CONTEXT if version == "v3.5" else None,
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError("TabPFN count predictions overflowed")
    return np.clip(counts, 0, None), model


# =============================================================================
# 6. RISK BREAKDOWN  ("when, where and with what am I likely to get sick?")
# =============================================================================

def build_risk_table(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred=None):
    """Attaches each model's test-period predicted counts, alongside the
    actual count, to the test panel's month/municipality/diagnosis columns -
    the input to plot_risk_breakdown()'s when/where/with-what aggregations."""
    table = test.select(["month", "savivaldybe", "diagnosis", "count"]).rename({"count": "actual"}).with_columns(
        xgboost=pl.Series(xgb_pred),
        embedding_mlp=pl.Series(mlp_pred),
        regularized_mlp=pl.Series(reg_pred),
        tabnet=pl.Series(tabnet_pred),
    )

    if ft_pred is not None:
        table = table.with_columns(ft_transformer=pl.Series(ft_pred))
    return table


PREDICTIONS_PATH = "cache/nvsc_predictions.npz"


def save_nvsc_predictions(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred,
                          path=PREDICTIONS_PATH):
    """Persist the test panel's id columns plus every model's predicted counts
    so plot_risk_breakdown can be rerun (--replot) without retraining."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_predictions(
        path,
        month=test["month"].to_numpy(),
        savivaldybe=test["savivaldybe"].to_numpy(),
        diagnosis=test["diagnosis"].to_numpy(),
        count=test["count"].to_numpy(),
        xgb_pred=np.asarray(xgb_pred),
        mlp_pred=np.asarray(mlp_pred),
        reg_pred=np.asarray(reg_pred),
        tabnet_pred=np.asarray(tabnet_pred),
        ft_pred=np.asarray(ft_pred),
    )
    print(f"saved {Path(path).resolve()}")


def replot_risk_breakdown(path=PREDICTIONS_PATH):
    """Rebuild the risk table + chart from a saved predictions npz - no training."""
    cached = load_predictions(path)
    test = pl.DataFrame({c: cached[c] for c in ("month", "savivaldybe", "diagnosis", "count")})
    risk_table = build_risk_table(
        test, cached["xgb_pred"], cached["mlp_pred"], cached["reg_pred"],
        cached["tabnet_pred"], cached.get("ft_pred"),
    )
    return plot_risk_breakdown(risk_table)


def plot_risk_breakdown(risk_table, top_n=RISK_TOP_N, out_path="figures/risk/nvsc_risk_breakdown.png"):
    """
    "When, where and with what am I likely to get sick?" - aggregates the
    test-period actual case counts and all available models' predicted counts by
    calendar month ("when"), municipality ("where") and diagnosis ("with
    what"), and plots actual vs. each model's prediction as grouped bars.
    Municipality/diagnosis panels are restricted to the top `top_n` by actual
    volume (61 municipalities / 94 diagnoses would be unreadable in full).
    """
    series = ["actual", "xgboost", "embedding_mlp", "regularized_mlp", "tabnet"]
    if "ft_transformer" in risk_table.columns:
        series.append("ft_transformer")
    colors = {"actual": "#111827", "xgboost": "#2563eb", "embedding_mlp": "#dc2626", "regularized_mlp": "#16a34a", "tabnet": "#9333ea", "ft_transformer": "#f59e0b"}
    labels = {"actual": "Actual", "xgboost": "XGBoost", "embedding_mlp": "Embedding MLP", "regularized_mlp": "Regularized MLP", "tabnet": "TabNet", "ft_transformer": "FT-Transformer"}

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
    grouped_bar(axes[0], "month", "When: total cases by calendar month", label_fn=lambda m: MONTH_NAMES[m - 1])
    grouped_bar(axes[1], "savivaldybe", f"Where: top {top_n} municipalities", top_n=top_n)
    grouped_bar(
        axes[2], "diagnosis", f"With what: top {top_n} diagnoses", top_n=top_n,
        label_fn=lambda d: d if len(d) <= 25 else d[:22] + "...",
    )
    # A few extreme count predictions can dominate linear-space totals even
    # when the log-space error is modest. Keep raw predictions, but make the
    # remaining model bars visible rather than hiding an outlier by clipping it.
    largest_prediction = max(risk_table[s].max() for s in series[1:])
    wide_range = largest_prediction > 100 * max(1, risk_table["actual"].max())
    if wide_range:
        for ax in axes:
            ax.set_yscale("symlog", linthresh=1)
        print("Risk chart: using symlog count axes because of extreme model predictions.")
    axes[0].set_ylabel("total cases (test period, symlog scale)" if wide_range else "total cases (test period)")
    axes[0].legend(fontsize=8)
    fig.suptitle("NVSC test period: when, where, and with what are people getting sick?")
    fig.tight_layout()

    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out


# =============================================================================
# 7. MAIN
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NVSC infectious-disease forecast comparison")
    parser.add_argument("--replot", action="store_true",
                        help=f"skip training and rebuild nvsc_risk_breakdown.png from {PREDICTIONS_PATH}")
    args = parser.parse_args()

    if args.replot:
        replot_risk_breakdown()
        raise SystemExit(0)

    panel, diagnoses, municipalities = load_panel()
    panel, muni_ids, diag_ids = add_features(panel, diagnoses, municipalities)
    train, test = time_split(panel)
    train, test = add_seasonal_profile(train, test)

    y_test = test["count"].to_numpy().astype(float)

    print("\nTest-set results (naive baselines vs. models):")
    persistence_rmsle = report("last-month-persistence", y_test, naive_persistence(test))
    report("same-month-last-year", y_test, naive_seasonal(test), persistence_rmsle)
    report("series-historical-mean", y_test, naive_series_mean(train, test), persistence_rmsle)

    xgb_pred, _ = fit_xgboost(train, test)
    report("XGBoost (GBDT)", y_test, xgb_pred, persistence_rmsle)

    print("Training embedding MLP...")
    mlp_pred, _ = fit_embedding_mlp(train, test, muni_ids, diag_ids)
    report("Embedding MLP (NumPy)", y_test, mlp_pred, persistence_rmsle)

    print("Training regularized MLP (dropout + weight decay)...")
    reg_pred, _ = fit_regularized_mlp(train, test, muni_ids, diag_ids)
    report("Regularized MLP (NumPy)", y_test, reg_pred, persistence_rmsle)

    print("\nTraining TabNet...")
    tabnet_pred, _ = fit_tabnet(train, test, muni_ids, diag_ids)
    report("TabNet", y_test, tabnet_pred, persistence_rmsle)

    print("Training FT-Transformer...")
    ft_pred, _ = fit_ft_transformer(train, test, muni_ids, diag_ids)
    report("FT-Transformer", y_test, ft_pred, persistence_rmsle)

    save_nvsc_predictions(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred)

    print("\nPlotting when/where/with-what risk breakdown...")
    risk_table = build_risk_table(test, xgb_pred, mlp_pred, reg_pred, tabnet_pred, ft_pred)
    plot_risk_breakdown(risk_table)
