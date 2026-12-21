"""
BPC x weather (oras.csv) analysis: correlation + forecast comparison.
==============================================================================
Answers two related questions about data/oras.csv (see weather_data.py)
against bpc_forecast.py's (municipality x event-category x month) emergency-
call panel:

1. Correlation analysis: does an event category's national monthly call count
   correlate with national-average weather at the same month or a 1-3 month
   lag? (e.g. you'd plausibly expect traffic/outdoor-accident categories to
   track winter precipitation/ice, or GMP calls to track summer heat.) BPC's
   panel is much shorter than NVSC's (~20 months vs. ~190), so correlations
   here are exploratory at best - MIN_OVERLAP_MONTHS is lowered accordingly
   and every result should be read with that small-sample caveat in mind.
2. Forecast comparison: does adding each municipality's local weather as a
   model feature improve BPC's forecasts? Re-runs XGBoost / Embedding MLP /
   Regularized MLP / TabNet / FT-Transformer with vs. without weather
   features, holding the panel, split and lag features identical.

Supports the same --granularity flag as bpc_forecast.py.

Run directly: `python src/bpc_weather_forecast.py` (top-level categories) or
`python src/bpc_weather_forecast.py --granularity leaf` (154 leaf event types).
"""

import argparse

import numpy as np
import polars as pl
import xgboost as xgb

if __package__:
    from .seeding import XGB_N_JOBS
    from .bpc_forecast import CAT_EMBED_DIM, FEATURE_COLS, GRANULARITIES, MUNI_EMBED_DIM
    from .bpc_forecast import fit_tabnet as base_fit_tabnet
    from .bpc_forecast import DualEmbeddingMLPRegressor
    from .bpc_forecast import add_features, load_panel, time_split
    from .bpc_forecast import naive_persistence, report
    from .ft_transformer_model import train_ft_transformer
    from .regularized_mlp import RegularizedEmbeddingMLP
    from .weather_data import WEATHER_FEATURE_COLS, TOP_N_CORRELATIONS
    from .weather_data import add_weather_features, load_station_weather, municipality_to_station
    from .weather_data import plot_correlation_chart, plot_model_comparison, series_weather_correlations
else:  # direct execution: python src/bpc_weather_forecast.py
    from seeding import XGB_N_JOBS
    from bpc_forecast import CAT_EMBED_DIM, FEATURE_COLS, GRANULARITIES, MUNI_EMBED_DIM
    from bpc_forecast import fit_tabnet as base_fit_tabnet
    from bpc_forecast import DualEmbeddingMLPRegressor
    from bpc_forecast import add_features, load_panel, time_split
    from bpc_forecast import naive_persistence, report
    from ft_transformer_model import train_ft_transformer
    from regularized_mlp import RegularizedEmbeddingMLP
    from weather_data import WEATHER_FEATURE_COLS, TOP_N_CORRELATIONS
    from weather_data import add_weather_features, load_station_weather, municipality_to_station
    from weather_data import plot_correlation_chart, plot_model_comparison, series_weather_correlations

# BPC's panel only spans ~20 months total (vs. NVSC's ~190) - nvsc_weather_forecast.py's
# 24-month overlap floor would discard every category here. One year is the lowest
# threshold that still rules out a "correlation" computed from a handful of points.
MIN_OVERLAP_MONTHS = 12


# =============================================================================
# FAST MODELS, PARAMETERIZED BY FEATURE SET  (baseline vs. baseline+weather)
# =============================================================================
# Thin wrappers around bpc_forecast.py's own model classes/hyperparameters,
# parameterized by `cont_cols` instead of hardcoding its module-level
# FEATURE_COLS, so the same fitting code can be run once per feature set.

def fit_xgboost(train, test, cont_cols):
    cols = cont_cols + ["muni_id", "cat_id"]
    x_train = train.select(cols).to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    x_test = test.select(cols).to_numpy()

    model = xgb.XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=XGB_N_JOBS,
    )
    model.fit(x_train, y_train)
    return np.clip(np.expm1(model.predict(x_test)), 0, None)


def fit_embedding_mlp(train, test, cont_cols, muni_ids, cat_ids):
    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, c_train = train["muni_id"].to_numpy(), train["cat_id"].to_numpy()
    m_test, c_test = test["muni_id"].to_numpy(), test["cat_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    # Same embedding-width widening rule as bpc_forecast.py's fit_embedding_mlp.
    cat_embed_dim = CAT_EMBED_DIM if len(cat_ids) <= 20 else 8

    model = DualEmbeddingMLPRegressor(
        n_municipalities=len(muni_ids), n_categories=len(cat_ids), n_continuous=len(cont_cols), cat_embed_dim=cat_embed_dim,
    )
    model.fit(m_train, c_train, x_train, y_train)
    return np.clip(np.expm1(model.predict(m_test, c_test, x_test)), 0, None)


def fit_regularized_mlp(train, test, cont_cols, muni_ids, cat_ids):
    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train, c_train = train["muni_id"].to_numpy(), train["cat_id"].to_numpy()
    m_test, c_test = test["muni_id"].to_numpy(), test["cat_id"].to_numpy()
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    cat_embed_dim = CAT_EMBED_DIM if len(cat_ids) <= 20 else 8

    model = RegularizedEmbeddingMLP(
        embed_sizes=[(len(muni_ids), MUNI_EMBED_DIM), (len(cat_ids), cat_embed_dim)], n_continuous=len(cont_cols),
    )
    model.fit([m_train, c_train], x_train, y_train)
    return np.clip(np.expm1(model.predict([m_test, c_test], x_test)), 0, None)


def fit_tabnet(train, test, cont_cols, muni_ids, cat_ids, granularity=None):
    # Shares bpc_forecast's feature assembly and per-granularity TABNET_PARAMS.
    return base_fit_tabnet(train, test, muni_ids, cat_ids, granularity=granularity, cont_cols=cont_cols)[0]



def fit_ft_transformer(train, test, cont_cols, muni_ids, cat_ids):
    cat_cols = ["muni_id", "cat_id"]
    y_train = np.log1p(train["count"].to_numpy().astype(float))

    prediction, _ = train_ft_transformer(
        train.select(cont_cols).to_numpy(), y_train, test.select(cont_cols).to_numpy(),
        train.select(cat_cols).to_numpy(), test.select(cat_cols).to_numpy(),
        cat_dims=[len(muni_ids), len(cat_ids)],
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
    parser.add_argument("--granularity", choices=sorted(GRANULARITIES), default="category",
                        help="'category' = ~11 top-level event groups (default); "
                             "'leaf' = ~154 leaf event-type codes")
    args = parser.parse_args()
    label_col = GRANULARITIES[args.granularity]["label_col"]
    min_total = GRANULARITIES[args.granularity]["min_total"]
    print(f"Granularity: {args.granularity} (label_col={label_col}, min_total={min_total})")

    panel, categories, municipalities = load_panel(label_col=label_col, min_category_total=min_total)
    panel, muni_ids, cat_ids = add_features(panel, categories, municipalities, label_col=label_col)

    station_monthly, national_monthly = load_station_weather()
    muni_to_station = municipality_to_station(municipalities, station_monthly["station"].unique().to_list())
    panel = add_weather_features(panel, muni_to_station, station_monthly, national_monthly)

    print("\n=== Correlation analysis: event-category counts vs. national weather ===")
    print(f"(BPC's panel only spans ~{panel['period'].n_unique()} months - treat these as exploratory, "
          f"not reliable estimates.)")
    corr_table = series_weather_correlations(panel, national_monthly, "category", min_overlap_months=MIN_OVERLAP_MONTHS)
    if corr_table.height:
        print(corr_table.sort(pl.col("corr").abs(), descending=True).head(TOP_N_CORRELATIONS))
        plot_correlation_chart(
            corr_table, "category", out_path=f"figures/weather/bpc_weather_correlations_{args.granularity}.png",
            title=f"BPC x weather ({args.granularity}): top {TOP_N_CORRELATIONS} category/weather-variable/lag correlations",
        )
    else:
        print("No category had enough overlapping months to compute a correlation - skipping the chart.")

    # oras.csv starts 2013-04, well before BPC's ~2022-2023 panel, so this should drop
    # ~nothing - kept for the same reason as nvsc_weather_forecast.py: guarantees the
    # with/without-weather comparison trains and tests on identical rows.
    panel = panel.drop_nulls(WEATHER_FEATURE_COLS)
    train, test = time_split(panel)
    y_test = test["count"].to_numpy().astype(float)

    print("\n=== Forecast comparison: baseline vs. baseline + weather features ===")
    persistence_rmsle = report("yesterday-persistence", y_test, naive_persistence(test))

    model_names = ["XGBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer"]
    results = {}
    for config, cont_cols in [("baseline", FEATURE_COLS), ("+ weather", FEATURE_COLS + WEATHER_FEATURE_COLS)]:
        print(f"\n-- {config} ({len(cont_cols)} continuous features) --")
        results[("XGBoost", config)] = report(
            "XGBoost", y_test, fit_xgboost(train, test, cont_cols), persistence_rmsle)
        results[("Embedding MLP", config)] = report(
            "Embedding MLP (NumPy)", y_test, fit_embedding_mlp(train, test, cont_cols, muni_ids, cat_ids), persistence_rmsle)
        results[("Regularized MLP", config)] = report(
            "Regularized MLP (NumPy)", y_test, fit_regularized_mlp(train, test, cont_cols, muni_ids, cat_ids), persistence_rmsle)
        print("Training TabNet...")
        results[("TabNet", config)] = report(
            "TabNet", y_test, fit_tabnet(train, test, cont_cols, muni_ids, cat_ids, args.granularity), persistence_rmsle)
        print("Training FT-Transformer...")
        results[("FT-Transformer", config)] = report(
            "FT-Transformer", y_test, fit_ft_transformer(train, test, cont_cols, muni_ids, cat_ids), persistence_rmsle)

    plot_model_comparison(
        results, model_names, f"BPC forecast ({args.granularity}): baseline vs. baseline + weather features",
        out_path=f"figures/weather/bpc_weather_model_comparison_{args.granularity}.png",
    )
