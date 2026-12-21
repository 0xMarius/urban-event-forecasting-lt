"""
Exogenous-series correlation analysis: panel counts vs. external monthly
series (air quality, weather), with optional deseasonalization.
==============================================================================
Extends weather_data.series_weather_correlations with two things the earlier
weather analysis lacked:

1. An arbitrary exogenous monthly table (period + one column per variable)
   instead of hardcoded WEATHER_VARS - air-quality pollutants and weather are
   just two different exog tables.
2. `deseasonalize=True`: before correlating, BOTH the group's monthly total
   series and the exog series are regressed on month-of-year dummies + a
   linear time trend over the overlapping months, and Pearson runs on the
   residuals. This separates "both series are seasonal" (e.g. a summer-peaking
   disease vs. any summer-peaking weather variable) from a genuine link.
   Multiple-testing control: each returned row carries p_value (scipy
   pearsonr) and q_value (Benjamini-Hochberg over every test in the table).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import pearsonr

if __package__:
    from .weather_data import CORRELATION_LAGS
else:  # direct execution: python src/exog_correlations.py
    from weather_data import CORRELATION_LAGS


def _deseasonalize(values, periods):
    """OLS residuals of `values` regressed on [intercept, linear trend,
    month-of-year dummies] built from `periods` (year*12+month convention,
    so period % 12 gives 12 distinct month-of-year values)."""
    periods = np.asarray(periods, dtype=float)
    months = (periods % 12).astype(int)
    trend = periods - periods.min()
    x = np.column_stack(
        [np.ones(len(periods)), trend, (months[:, None] == np.arange(12)).astype(float)]
    )
    beta, *_ = np.linalg.lstsq(x, values, rcond=None)
    return values - x @ beta


def _benjamini_hochberg(p_values):
    """BH-adjusted q values: q_(i) = min(1, min_{j>=i} n * p_(j) / j)."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    q = np.empty(n)
    running_min = 1.0
    for rank_from_top, idx in enumerate(np.argsort(p)[::-1], start=1):
        j = n - rank_from_top + 1
        running_min = min(running_min, p[idx] * n / j)
        q[idx] = min(running_min, 1.0)
    return q


def series_exog_correlations(panel, exog_monthly, exog_vars, group_col, value_col="count",
                             lags=CORRELATION_LAGS, min_overlap_months=24, deseasonalize=False):
    """Pearson correlation between each `group_col` value's national monthly
    `value_col` total and each column of `exog_monthly` at each lag. Mirrors
    weather_data.series_weather_correlations (same lag semantics: exog period
    shifted +lag aligns it to panel rows lag months later), plus p_value and
    BH q_value columns, and the optional deseasonalization described above."""
    national_totals = panel.group_by([group_col, "period"]).agg(pl.col(value_col).sum().alias(value_col))

    rows = []
    for lag in lags:
        lagged = exog_monthly.with_columns(period=pl.col("period") + lag)
        joined = national_totals.join(lagged, on="period", how="inner")
        for var in exog_vars:
            per_group = joined.select([group_col, "period", value_col, var]).drop_nulls()
            for key, sub in per_group.group_by(group_col):
                if sub.height < min_overlap_months:
                    continue
                x = sub[value_col].to_numpy().astype(np.float64)
                y = sub[var].to_numpy().astype(np.float64)
                if deseasonalize:
                    periods = sub["period"].to_numpy().astype(np.float64)
                    x = _deseasonalize(x, periods)
                    y = _deseasonalize(y, periods)
                if x.std() == 0 or y.std() == 0:
                    continue
                corr, p_value = pearsonr(x, y)
                if np.isfinite(corr):
                    rows.append({group_col: key[0], "var": var, "lag": lag, "corr": corr,
                                 "n_months": sub.height, "p_value": p_value})
    if not rows:
        return pl.DataFrame(
            schema={group_col: pl.String, "var": pl.String, "lag": pl.Int64, "corr": pl.Float64,
                    "n_months": pl.UInt32, "p_value": pl.Float64, "q_value": pl.Float64}
        )
    table = pl.DataFrame(rows)
    table = table.with_columns(
        pl.Series("q_value", _benjamini_hochberg(table["p_value"].to_numpy()))
    )
    return table


def plot_exog_correlation_comparison(corr_table, group_col, title, out_path, top_n=10):
    """Side-by-side horizontal bars of the top-|corr| rows from the raw
    (adjusted=false) vs. deseasonalized (adjusted=true) halves of one
    correlation table. A `*` suffix marks q_value < 0.05 hits."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.42 * top_n + 2.5), sharey=False)
    for ax, adjusted, panel_title in [
        (axes[0], False, "raw"),
        (axes[1], True, "deseasonalized (month dummies + trend removed)"),
    ]:
        top = (
            corr_table.filter(pl.col("adjusted") == adjusted)
            .sort(pl.col("corr").abs(), descending=True)
            .head(top_n)
        )
        labels = [
            f"{str(row[group_col])[:24]}  /  {row['var']} (lag {row['lag']})"
            + (" *" if row["q_value"] < 0.05 else "")
            for row in top.iter_rows(named=True)
        ]
        values = top["corr"].to_list()
        colors = ["#16a34a" if v > 0 else "#dc2626" for v in values]
        y = np.arange(len(labels))
        ax.barh(y, values, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Pearson correlation")
        ax.set_title(f"{panel_title}  (* = q < 0.05)", fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()

    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out
