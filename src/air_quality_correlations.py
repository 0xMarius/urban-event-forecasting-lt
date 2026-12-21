"""
Air-quality (+ weather) exogenous correlation analysis: NVSC / KET / BPC.
==============================================================================
Correlation analysis only - NO model training. For each dataset/granularity,
correlates every group's national monthly count series against:

  - air-quality pollutants (data/air_quality_hourly.parquet via
    air_quality_data.load_air_quality_monthly: so2, no2, pm10, o3), and
  - national-average weather (weather_data.load_station_weather: oro_temp,
    santyk_oro_dregme, kritutliu_kiekis),

each both raw and seasonality-adjusted (month-of-year dummies + linear trend
regressed out of both series - see exog_correlations.py). This answers whether
the earlier weather correlations were genuine links or just shared
seasonality: a correlation that survives deseasonalization is the interesting
kind; one that dies was two seasonal series talking past each other.

Full tables -> results_local/exog_correlations/<dataset>_<granularity>.csv
(columns: <group>, var, lag, corr, n_months, p_value, q_value, adjusted,
source), and side-by-side raw/deseasonalized bar charts next to them.

Run directly: `python src/air_quality_correlations.py [--dataset nvsc|ket|bpc|all]`
"""

import argparse
import sys
from pathlib import Path

import polars as pl

if __package__:
    from . import bpc_forecast, ket_forecast, nvsc_forecast
    from .air_quality_data import POLLUTANTS, load_air_quality_monthly
    from .exog_correlations import plot_exog_correlation_comparison, series_exog_correlations
    from .weather_data import WEATHER_VARS, load_station_weather
else:  # direct execution: python src/air_quality_correlations.py
    import bpc_forecast
    import ket_forecast
    import nvsc_forecast
    from air_quality_data import POLLUTANTS, load_air_quality_monthly
    from exog_correlations import plot_exog_correlation_comparison, series_exog_correlations
    from weather_data import WEATHER_VARS, load_station_weather

OUT_DIR = Path("results_local/exog_correlations")
TOP_PRINT = 10
SURVIVE_TOP_N = 15

BPC_MIN_OVERLAP_MONTHS = 12  # same value bpc_weather_forecast.py uses - panel is ~20 months


def _load_panel(dataset, granularity):
    """Panels built exactly like the matching *_weather_forecast.py script:
    load_panel + add_features, before any weather join or train/test split."""
    if dataset == "nvsc":
        panel, diagnoses, municipalities = nvsc_forecast.load_panel()
        panel, _, _ = nvsc_forecast.add_features(panel, diagnoses, municipalities)
        return panel, "diagnosis", 24, "NVSC"  # only granularity-free dataset
    if dataset == "bpc":
        label_col = bpc_forecast.GRANULARITIES[granularity]["label_col"]
        min_total = bpc_forecast.GRANULARITIES[granularity]["min_total"]
        panel, categories, municipalities = bpc_forecast.load_panel(
            label_col=label_col, min_category_total=min_total)
        panel, _, _ = bpc_forecast.add_features(panel, categories, municipalities, label_col=label_col)
        return panel, "category", BPC_MIN_OVERLAP_MONTHS, f"BPC ({granularity})"
    if dataset == "ket":
        min_total = ket_forecast.GRANULARITIES[granularity]["min_total"]
        panel, labels = ket_forecast.load_panel(granularity=granularity, min_total=min_total)
        panel, _ = ket_forecast.add_features(panel, labels, granularity=granularity)
        return panel, "label", 24, f"KET ({granularity})"
    raise ValueError(f"unknown dataset {dataset}")


def _run_one(name, title, panel, group_col, min_overlap_months, exogs, exploratory=False):
    tables = []
    for source, (exog_monthly, exog_vars) in exogs.items():
        for adjusted in (False, True):
            t = series_exog_correlations(
                panel, exog_monthly, exog_vars, group_col,
                min_overlap_months=min_overlap_months, deseasonalize=adjusted,
            )
            if t.height == 0:
                print(f"  [{source} {'deseasonalized' if adjusted else 'raw'}]: no group had "
                      f">= {min_overlap_months} overlapping months - no correlations")
                continue
            tables.append(t.with_columns(adjusted=pl.lit(adjusted), source=pl.lit(source)))
    table = pl.concat(tables) if tables else None

    print(f"\n=== {title} ===")
    if exploratory:
        print("(short ~20-month panel - treat all of these as exploratory, not reliable estimates.)")
    if table is None:
        print("no correlations computed at all - skipping CSV/plot")
        return None

    out_csv = OUT_DIR / f"{name}.csv"
    table.write_csv(out_csv)
    print(f"{table.height} correlation rows -> {out_csv}")

    des_sig = table.filter(pl.col("adjusted") & (pl.col("q_value") < 0.05))
    top = des_sig.sort(pl.col("corr").abs(), descending=True).head(TOP_PRINT)
    print(f"top {TOP_PRINT} deseasonalized correlations with q < 0.05:")
    print(top)

    raw_top = table.filter(~pl.col("adjusted")).sort(pl.col("corr").abs(), descending=True).head(SURVIVE_TOP_N)
    sig_keys = {
        (row[group_col], row["var"], row["lag"]) for row in des_sig.iter_rows(named=True)
    }
    n_survive = sum(
        1 for row in raw_top.iter_rows(named=True)
        if (row[group_col], row["var"], row["lag"]) in sig_keys
    )
    print(f"{n_survive}/{SURVIVE_TOP_N} of the raw top-{SURVIVE_TOP_N} |corr| hits "
          f"remain significant (q < 0.05) after deseasonalization")

    plot_title = f"{title}: raw vs. deseasonalized exogenous correlations"
    if exploratory:
        plot_title += " (exploratory: short panel)"
    plot_exog_correlation_comparison(
        table, group_col, plot_title, out_path=OUT_DIR / f"{name}.png")
    return table


def main():
    sys.stdout.reconfigure(errors="replace")  # Lithuanian labels vs. cp1252 consoles
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["nvsc", "ket", "bpc", "all"], default="all")
    args = parser.parse_args()

    _, national_monthly = load_station_weather()
    air_monthly = load_air_quality_monthly()
    exogs = {
        "air": (air_monthly, list(POLLUTANTS)),
        "weather": (national_monthly, WEATHER_VARS),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.dataset in ("nvsc", "all"):
        jobs.append(("nvsc", None))
    if args.dataset in ("bpc", "all"):
        jobs += [("bpc", "category"), ("bpc", "leaf")]
    if args.dataset in ("ket", "all"):
        jobs += [("ket", "article"), ("ket", "part")]

    for dataset, granularity in jobs:
        panel, group_col, min_overlap, title = _load_panel(dataset, granularity)
        name = dataset if dataset == "nvsc" else f"{dataset}_{granularity}"
        _run_one(name, title, panel, group_col, min_overlap, exogs,
                 exploratory=(dataset == "bpc"))


if __name__ == "__main__":
    main()
