"""
KET x weather (oras.csv) analysis: correlation + forecast comparison.
==============================================================================
Answers two related questions about data/oras.csv (see weather_data.py)
against ket_forecast.py's (article x month) traffic-offence panel:

1. Correlation analysis: does an offence article's national monthly citation
   count correlate with national-average weather at the same month or a 1-3
   month lag? (e.g. you'd plausibly expect speeding/overtaking articles to
   track dry-road summer months, or some articles to track winter ice/snow.)
2. Forecast comparison: does adding national weather as a model feature
   improve KET's forecasts? Re-runs XGBoost / Embedding MLP / Regularized MLP
   / TabNet / FT-Transformer with vs. without weather features, holding the
   panel, split and lag features identical.

Unlike BPC/NVSC, KetPazeidejas has no location column at all (see
ket_forecast.py's own module docstring), so there's no municipality -> weather
-station mapping here - every row gets the same national-average weather for
its month, via weather_data.add_national_weather_features().

Supports the same --granularity flag as ket_forecast.py.

Run directly: `python src/ket_weather_forecast.py` (article-level) or
`python src/ket_weather_forecast.py --granularity part` (article+part level).
"""

import argparse

import numpy as np
import polars as pl
import xgboost as xgb

if __package__:
    from .seeding import XGB_N_JOBS
    from .ft_transformer_model import train_ft_transformer
    from .ket_forecast import ARTICLE_EMBED_DIM, FEATURE_COLS, GRANULARITIES
    from .ket_forecast import fit_tabnet as base_fit_tabnet
    from .ket_forecast import EmbeddingMLPRegressor
    from .ket_forecast import add_features, load_panel, time_split
    from .ket_forecast import naive_persistence, report
    from .regularized_mlp import RegularizedEmbeddingMLP
    from .weather_data import WEATHER_FEATURE_COLS, TOP_N_CORRELATIONS
    from .weather_data import add_national_weather_features, load_station_weather
    from .weather_data import plot_correlation_chart, plot_model_comparison, series_weather_correlations
else:  # direct execution: python src/ket_weather_forecast.py
    from seeding import XGB_N_JOBS
    from ft_transformer_model import train_ft_transformer
    from ket_forecast import ARTICLE_EMBED_DIM, FEATURE_COLS, GRANULARITIES
    from ket_forecast import fit_tabnet as base_fit_tabnet
    from ket_forecast import EmbeddingMLPRegressor
    from ket_forecast import add_features, load_panel, time_split
    from ket_forecast import naive_persistence, report
    from regularized_mlp import RegularizedEmbeddingMLP
    from weather_data import WEATHER_FEATURE_COLS, TOP_N_CORRELATIONS
    from weather_data import add_national_weather_features, load_station_weather
    from weather_data import plot_correlation_chart, plot_model_comparison, series_weather_correlations

MIN_OVERLAP_MONTHS = 24  # KET's panel (84 months) is long enough to keep NVSC's 2-year floor


# =============================================================================
# FAST MODELS, PARAMETERIZED BY FEATURE SET  (baseline vs. baseline+weather)
# =============================================================================
# Thin wrappers around ket_forecast.py's own model classes/hyperparameters,
# parameterized by `cont_cols` instead of hardcoding its module-level
# FEATURE_COLS, so the same fitting code can be run once per feature set.

def fit_xgboost(train, test, cont_cols):
    cols = cont_cols + ["label_id"]
    x_train = train.select(cols).to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    x_test = test.select(cols).to_numpy()

    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=XGB_N_JOBS,
    )
    model.fit(x_train, y_train)
    return np.clip(np.expm1(model.predict(x_test)), 0, None)


def fit_embedding_mlp(train, test, cont_cols, label_ids):
    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    l_train, l_test = train["label_id"].to_numpy(), test["label_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Same embedding-width widening rule as ket_forecast.py's fit_embedding_mlp.
    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8

    model = EmbeddingMLPRegressor(n_labels=len(label_ids), n_continuous=len(cont_cols), embed_dim=embed_dim)
    model.fit(l_train, x_train, y_train)
    return np.clip(np.expm1(model.predict(l_test, x_test)), 0, None)


def fit_regularized_mlp(train, test, cont_cols, label_ids):
    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    l_train, l_test = train["label_id"].to_numpy(), test["label_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8

    model = RegularizedEmbeddingMLP(embed_sizes=[(len(label_ids), embed_dim)], n_continuous=len(cont_cols))
    model.fit([l_train], x_train, y_train)
    return np.clip(np.expm1(model.predict([l_test], x_test)), 0, None)


def fit_tabnet(train, test, cont_cols, label_ids, granularity=None):
    # Shares ket_forecast's feature assembly and per-granularity TABNET_PARAMS.
    return base_fit_tabnet(train, test, label_ids, granularity=granularity, cont_cols=cont_cols)[0]



def fit_ft_transformer(train, test, cont_cols, label_ids):
    cat_cols = ["label_id"]
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    prediction, _ = train_ft_transformer(
        train.select(cont_cols).to_numpy(), y_train, test.select(cont_cols).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(label_ids)],
        task="regression", train_times=train["period"].to_numpy(),
    )
    counts = np.expm1(prediction.astype(np.float64))
    if not np.isfinite(counts).all():
        raise FloatingPointError("FT-Transformer count predictions overflowed")
    return np.clip(counts, 0, None)


# =============================================================================
# MAIN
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

    _, national_monthly = load_station_weather()
    panel = add_national_weather_features(panel, national_monthly)

    print("\n=== Correlation analysis: article citation counts vs. national weather ===")
    corr_table = series_weather_correlations(panel, national_monthly, "label", min_overlap_months=MIN_OVERLAP_MONTHS)
    print(corr_table.sort(pl.col("corr").abs(), descending=True).head(TOP_N_CORRELATIONS))
    plot_correlation_chart(
        corr_table, "label", out_path=f"figures/weather/ket_weather_correlations_{args.granularity}.png",
        title=f"KET x weather ({args.granularity}): top {TOP_N_CORRELATIONS} article/weather-variable/lag correlations",
    )

    # oras.csv starts 2013-04, well before KET's 2018+ panel, so this should drop
    # ~nothing - kept for the same reason as the other <dataset>_weather_forecast.py
    # scripts: guarantees the with/without-weather comparison trains and tests on
    # identical rows.
    panel = panel.drop_nulls(WEATHER_FEATURE_COLS)
    train, test = time_split(panel)
    y_test = test["count"].to_numpy().astype(float)

    print("\n=== Forecast comparison: baseline vs. baseline + weather features ===")
    persistence_rmsle = report("last-month-persistence", y_test, naive_persistence(test))

    model_names = ["XGBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer"]
    results = {}
    for config, cont_cols in [("baseline", FEATURE_COLS), ("+ weather", FEATURE_COLS + WEATHER_FEATURE_COLS)]:
        print(f"\n-- {config} ({len(cont_cols)} continuous features) --")
        results[("XGBoost", config)] = report(
            "XGBoost", y_test, fit_xgboost(train, test, cont_cols), persistence_rmsle)
        results[("Embedding MLP", config)] = report(
            "Embedding MLP (NumPy)", y_test, fit_embedding_mlp(train, test, cont_cols, label_ids), persistence_rmsle)
        results[("Regularized MLP", config)] = report(
            "Regularized MLP (NumPy)", y_test, fit_regularized_mlp(train, test, cont_cols, label_ids), persistence_rmsle)
        print("Training TabNet...")
        results[("TabNet", config)] = report(
            "TabNet", y_test, fit_tabnet(train, test, cont_cols, label_ids, args.granularity), persistence_rmsle)
        print("Training FT-Transformer...")
        results[("FT-Transformer", config)] = report(
            "FT-Transformer", y_test, fit_ft_transformer(train, test, cont_cols, label_ids), persistence_rmsle)

    plot_model_comparison(
        results, model_names, f"KET forecast ({args.granularity}): baseline vs. baseline + weather features",
        out_path=f"figures/weather/ket_weather_model_comparison_{args.granularity}.png",
    )
