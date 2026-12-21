"""
Train/test split visualization: BPC, KET, NOTAM, NVSC.
==============================================================================
For each forecast script's own time_split() (chronological - last
TEST_FRACTION of periods/days held out, see count_panel.py and notam_forecast.py),
plots the dataset's series over time, with points colored by whether that
time step landed in the train or test split and a vertical line at the split
boundary. A visual check that every script's "no random splits, time-ordered
only" design (see docs/notes/tabular-dataset-dl-methods.md's note on temporal
distribution shift) matches what actually gets fed to the models: each plot
is built from the same load_panel -> add_features -> time_split pipeline
each forecast script itself runs, not a separate recomputation.

Two views per dataset:
  - Aggregate (*_train_test_split.png): the whole panel collapsed to one
    number per time step - summed count per month for BPC/KET/NVSC, count of
    active zones per day for NOTAM.
  - Detail (*_train_test_split_detail*.png): small multiples of the
    TOP_K_SERIES highest-volume individual series (e.g. a single
    municipality x category for BPC), so the split is also visible at the
    per-series resolution the models actually train on, not just in
    aggregate.

Run directly: `python src/plot_train_test_split.py`
"""

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from bpc_forecast import GRANULARITIES as BPC_GRANULARITIES
from bpc_forecast import add_features as bpc_add_features
from bpc_forecast import load_panel as bpc_load_panel
from bpc_forecast import time_split as bpc_time_split
from ket_forecast import GRANULARITIES as KET_GRANULARITIES
from ket_forecast import add_features as ket_add_features
from ket_forecast import load_panel as ket_load_panel
from ket_forecast import time_split as ket_time_split
from notam_forecast import add_features as notam_add_features
from notam_forecast import load_panel as notam_load_panel
from notam_forecast import time_split as notam_time_split
from nvsc_forecast import add_features as nvsc_add_features
from nvsc_forecast import load_panel as nvsc_load_panel
from nvsc_forecast import time_split as nvsc_time_split

TRAIN_COLOR = "#2563eb"
TEST_COLOR = "#dc2626"
SPLIT_COLOR = "#6b7280"
TOP_K_SERIES = 9  # how many individual series to show in the small-multiples detail plots
DETAIL_GRID_COLS = 3


# =============================================================================
# 1. HELPERS  (period -> date, aggregation, plotting)
# =============================================================================

def period_to_date(period):
    """Inverts the `period = year*12 + month` encoding shared by
    bpc_forecast.py/ket_forecast.py/nvsc_forecast.py (month = ((period-1) % 12)
    + 1 - the exact formula each of those scripts' add_features() uses) into a
    first-of-month date, purely for a readable time axis here."""
    month = (period - 1) % 12 + 1
    year = (period - month) // 12
    return dt.date(year, month, 1)


def monthly_series(df, value_col="count"):
    """Total `value_col` per calendar month, from a (label x ... x period) panel."""
    agg = df.group_by("period").agg(pl.col(value_col).sum().alias("total")).sort("period")
    dates = [period_to_date(p) for p in agg["period"].to_list()]
    return dates, agg["total"].to_list()


def daily_series(df, date_col, value_col):
    """Total `value_col` per calendar day, from a (zone x day) panel."""
    agg = df.group_by(date_col).agg(pl.col(value_col).sum().alias("total")).sort(date_col)
    return agg[date_col].to_list(), agg["total"].to_list()


def plot_split(ax, train, test, title, ylabel):
    train_x, train_y = train
    test_x, test_y = test
    ax.scatter(train_x, train_y, s=14, color=TRAIN_COLOR, label="train")
    ax.scatter(test_x, test_y, s=14, color=TEST_COLOR, label="test")
    if test_x:
        ax.axvline(min(test_x), color=SPLIT_COLOR, linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", labelrotation=30)


def save(fig, path):
    out = (Path("figures/splits") / path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)


def plot_small_multiples(train, test, group_cols, value_col, time_col, is_date, title, ylabel, fname, k=TOP_K_SERIES):
    """
    Grid of small per-series time plots - the `k` individual series (by
    combined train+test volume) a panel's (e.g. municipality x category)
    `group_cols` identify - each with its own train (blue) / test (red)
    points and split line, so the chronological split is checkable at the
    resolution the models actually see, not just in the aggregate plot.
    """
    combined = pl.concat([train.select(group_cols + [value_col]), test.select(group_cols + [value_col])])
    top = (
        combined.group_by(group_cols)
        .agg(pl.col(value_col).sum().alias("total"))
        .sort("total", descending=True)
        .head(k)
    )

    n = top.height
    ncols = min(DETAIL_GRID_COLS, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3 * nrows), squeeze=False)

    for ax, row in zip(axes.flat, top.iter_rows(named=True)):
        mask = pl.lit(True)
        for col in group_cols:
            mask = mask & (pl.col(col) == row[col])
        tr = train.filter(mask).sort(time_col)
        te = test.filter(mask).sort(time_col)

        if is_date:
            tr_x, te_x = tr[time_col].to_list(), te[time_col].to_list()
        else:
            tr_x = [period_to_date(p) for p in tr[time_col].to_list()]
            te_x = [period_to_date(p) for p in te[time_col].to_list()]
        tr_y, te_y = tr[value_col].to_list(), te[value_col].to_list()

        ax.plot(tr_x, tr_y, "-o", color=TRAIN_COLOR, markersize=3, linewidth=1, label="train")
        ax.plot(te_x, te_y, "-o", color=TEST_COLOR, markersize=3, linewidth=1, label="test")
        if te_x:
            ax.axvline(min(te_x), color=SPLIT_COLOR, linestyle="--", linewidth=1)
        ax.set_title(" / ".join(str(row[col]) for col in group_cols), fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)

    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.supylabel(ylabel)
    fig.tight_layout()
    save(fig, fname)


# =============================================================================
# 2. ONE FIGURE PER DATASET  (both granularities side by side where relevant)
# =============================================================================

def plot_bpc():
    fig, axes = plt.subplots(1, len(BPC_GRANULARITIES), figsize=(6.5 * len(BPC_GRANULARITIES), 4.2), squeeze=False)
    for ax, granularity in zip(axes[0], sorted(BPC_GRANULARITIES)):
        label_col = BPC_GRANULARITIES[granularity]["label_col"]
        min_total = BPC_GRANULARITIES[granularity]["min_total"]
        panel, categories, municipalities = bpc_load_panel(label_col=label_col, min_category_total=min_total)
        panel, muni_ids, cat_ids = bpc_add_features(panel, categories, municipalities, label_col=label_col)
        train, test = bpc_time_split(panel)
        plot_split(ax, monthly_series(train), monthly_series(test), f"BPC ({granularity})", "total monthly events")

        plot_small_multiples(
            train, test, group_cols=["savivaldybe", "category"], value_col="count", time_col="period", is_date=False,
            title=f"BPC ({granularity}): top {TOP_K_SERIES} series by volume - train/test split",
            ylabel="monthly events", fname=f"bpc_train_test_split_detail_{granularity}.png",
        )
    fig.suptitle("BPC emergency-call panel: train/test split over time")
    fig.tight_layout()
    save(fig, "bpc_train_test_split.png")


def plot_ket():
    fig, axes = plt.subplots(1, len(KET_GRANULARITIES), figsize=(6.5 * len(KET_GRANULARITIES), 4.2), squeeze=False)
    for ax, granularity in zip(axes[0], sorted(KET_GRANULARITIES)):
        min_total = KET_GRANULARITIES[granularity]["min_total"]
        panel, labels = ket_load_panel(granularity=granularity, min_total=min_total)
        panel, label_ids = ket_add_features(panel, labels, granularity=granularity)
        train, test = ket_time_split(panel)
        plot_split(ax, monthly_series(train), monthly_series(test), f"KET ({granularity})", "total monthly citations")

        plot_small_multiples(
            train, test, group_cols=["label"], value_col="count", time_col="period", is_date=False,
            title=f"KET ({granularity}): top {TOP_K_SERIES} series by volume - train/test split",
            ylabel="monthly citations", fname=f"ket_train_test_split_detail_{granularity}.png",
        )
    fig.suptitle("KET traffic-offence panel: train/test split over time")
    fig.tight_layout()
    save(fig, "ket_train_test_split.png")


def plot_notam():
    panel = notam_load_panel()
    panel, zone_ids = notam_add_features(panel)
    train, test = notam_time_split(panel)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    plot_split(
        ax,
        daily_series(train, "rezervation_date", "active"),
        daily_series(test, "rezervation_date", "active"),
        "NOTAM zone-activation panel",
        "zones active that day",
    )
    fig.suptitle("NOTAM zone-activation panel: train/test split over time")
    fig.tight_layout()
    save(fig, "notam_train_test_split.png")

    plot_small_multiples(
        train, test, group_cols=["zone_name"], value_col="active", time_col="rezervation_date", is_date=True,
        title=f"NOTAM: top {TOP_K_SERIES} zones by activations - train/test split",
        ylabel="active (0/1)", fname="notam_train_test_split_detail.png",
    )


def plot_nvsc():
    panel, diagnoses, municipalities = nvsc_load_panel()
    panel, muni_ids, diag_ids = nvsc_add_features(panel, diagnoses, municipalities)
    train, test = nvsc_time_split(panel)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    plot_split(ax, monthly_series(train), monthly_series(test), "NVSC infectious-disease panel", "total monthly cases")
    fig.suptitle("NVSC infectious-disease panel: train/test split over time")
    fig.tight_layout()
    save(fig, "nvsc_train_test_split.png")

    plot_small_multiples(
        train, test, group_cols=["savivaldybe", "diagnosis"], value_col="count", time_col="period", is_date=False,
        title=f"NVSC: top {TOP_K_SERIES} series by volume - train/test split",
        ylabel="monthly cases", fname="nvsc_train_test_split_detail.png",
    )


if __name__ == "__main__":
    plot_bpc()
    plot_ket()
    plot_notam()
    plot_nvsc()
