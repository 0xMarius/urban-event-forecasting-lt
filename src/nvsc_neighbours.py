"""
NVSC neighbour-feature experiment: does last month's disease count in the
neighbouring municipalities improve XGBoost?
===========================================================================
The NVSC features describe the series itself (lag1, lag2, lag12, rate3), the
national all-disease total and the diagnosis's seasonal share. Nothing says
what the same diagnosis is doing next door, which is the "spatial" part of
endemic-epidemic surveillance models (hhh4).

Feature sets, all on identical rows, split and XGBoost settings (main run):
  base        nvsc_forecast.FEATURE_COLS
  diagnosis   + diag_lag1, diag_rate3: the same diagnosis's national count last
                month and 3-month mean, excluding this municipality. A control:
                if neighbours help only because they add diagnosis-wide signal,
                this set helps as much.
  neighbours  + nb_lag1, nb_rate3: the same quantities averaged over the
                neighbouring municipalities (resources/lt_municipality_adjacency.csv).
  both        + all four.
"Lietuva" (national or unassigned cases) has no neighbours; its nb_* features are
missing values, which XGBoost handles natively.

Every score is also split into test rows whose actual count is 0 and rows with
at least one case (90% of NVSC rows are 0).

Rows are appended to results_local/nvsc_neighbours/runs.csv as each run
finishes; a rerun skips the (feature_set, seed) cells already there.

Run from the repository root (do not set OMP_NUM_THREADS=1, see HANDOFF.md):
    uv run python src/nvsc_neighbours.py              # 4 feature sets x 5 seeds
    uv run python src/nvsc_neighbours.py --plot-only
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import xgboost as xgb

if __package__:
    from .nvsc_forecast import (FEATURE_COLS, add_features, add_seasonal_profile, load_panel,
                                naive_persistence, rmsle, time_split)
    from .seeding import XGB_N_JOBS, offset_seed, set_seed_offset
else:  # direct execution: python src/nvsc_neighbours.py
    from nvsc_forecast import (FEATURE_COLS, add_features, add_seasonal_profile, load_panel,
                               naive_persistence, rmsle, time_split)
    from seeding import XGB_N_JOBS, offset_seed, set_seed_offset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Lithuanian labels on a cp1252 console

ADJACENCY = Path("resources/lt_municipality_adjacency.csv")
OUT_DIR = Path("results_local/nvsc_neighbours")
RUNS_CSV = OUT_DIR / "runs.csv"
SUMMARY_CSV = OUT_DIR / "summary.csv"
PLOT_PATH = OUT_DIR / "nvsc_neighbours.png"
SEED_SUMMARY = Path("results_local/seeds/seed_summary.csv")

KEYS = ["savivaldybe", "diagnosis"]
EXTRA = {
    "base": [],
    "diagnosis": ["diag_lag1", "diag_rate3"],
    "neighbours": ["nb_lag1", "nb_rate3"],
    "both": ["diag_lag1", "diag_rate3", "nb_lag1", "nb_rate3"],
}
CSV_COLUMNS = ["feature_set", "seed", "rmsle", "skill_vs_persistence", "rmsle_zero", "rmsle_nonzero",
               "n_test", "n_nonzero", "seconds"]

# Same settings as nvsc_forecast.fit_xgboost; the base rows check that they match.
XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist")


# =============================================================================
# Features
# =============================================================================

def series_lags(panel):
    """lag1 and rate3 (mean of the last 3 months) per series, as of the month before."""
    return panel.sort(KEYS + ["period"]).with_columns(
        s_lag1=pl.col("count").shift(1).over(KEYS),
        s_rate3=pl.col("count").shift(1).rolling_mean(window_size=3).over(KEYS),
    ).select(KEYS + ["period", "s_lag1", "s_rate3"])


def neighbour_features(panel, adjacency):
    """nb_lag1 / nb_rate3: mean of the neighbours' s_lag1 / s_rate3 for the same diagnosis."""
    lags = series_lags(panel)
    nb = (
        adjacency.join(lags.rename({"savivaldybe": "neighbour"}), on="neighbour", how="inner")
        .group_by(KEYS + ["period"])
        .agg(nb_lag1=pl.col("s_lag1").mean(), nb_rate3=pl.col("s_rate3").mean())
    )
    return nb


def diagnosis_features(panel):
    """diag_lag1 / diag_rate3: the diagnosis's national s_lag1 / s_rate3 minus this municipality's."""
    lags = series_lags(panel)
    national = lags.group_by(["diagnosis", "period"]).agg(
        nat_lag1=pl.col("s_lag1").sum(), nat_rate3=pl.col("s_rate3").sum())
    return lags.join(national, on=["diagnosis", "period"], how="left").select(
        KEYS + ["period"],
        diag_lag1=pl.col("nat_lag1") - pl.col("s_lag1"),
        diag_rate3=pl.col("nat_rate3") - pl.col("s_rate3"),
    )


def build(panel, diagnoses, municipalities, adjacency):
    features, _, _ = add_features(panel, diagnoses, municipalities)
    train, test = time_split(features)
    train, test = add_seasonal_profile(train, test)
    nb = neighbour_features(panel, adjacency)
    diag = diagnosis_features(panel)

    def extend(df):
        return (df.join(nb, on=KEYS + ["period"], how="left", maintain_order="left")
                  .join(diag, on=KEYS + ["period"], how="left", maintain_order="left"))
    return extend(train), extend(test)


def load_adjacency(path=ADJACENCY):
    return pl.read_csv(path, encoding="utf8")


# =============================================================================
# Model and scoring
# =============================================================================

def fit_xgboost(train, test, extra):
    cols = FEATURE_COLS + extra + ["muni_id", "diag_id"]
    model = xgb.XGBRegressor(**XGB_PARAMS, random_state=offset_seed(42), n_jobs=XGB_N_JOBS)
    model.fit(train.select(cols).to_numpy(), np.log1p(train["count"].to_numpy().astype(float)))
    return np.clip(np.expm1(model.predict(test.select(cols).to_numpy())), 0, None)


def scores(pred, y_true, persistence_rmsle):
    zero = y_true == 0
    value = rmsle(pred, y_true)
    return {"rmsle": value, "skill_vs_persistence": 1.0 - value / persistence_rmsle,
            "rmsle_zero": rmsle(pred[zero], y_true[zero]), "rmsle_nonzero": rmsle(pred[~zero], y_true[~zero]),
            "n_test": len(y_true), "n_nonzero": int((~zero).sum())}


def run(n_seeds, feature_sets):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if RUNS_CSV.exists():
        with open(RUNS_CSV, newline="", encoding="utf-8") as f:
            done = {(r["feature_set"], r["seed"]) for r in csv.DictReader(f)}
    new_file = not RUNS_CSV.exists() or RUNS_CSV.stat().st_size == 0

    panel, diagnoses, municipalities = load_panel()
    adjacency = load_adjacency()
    missing = set(municipalities) - set(adjacency["savivaldybe"]) - {"Lietuva"}
    if missing:
        sys.exit(f"municipalities without adjacency rows: {sorted(missing)}")
    train, test = build(panel, diagnoses, municipalities, adjacency)
    y_test = test["count"].to_numpy().astype(float)
    persistence_rmsle = rmsle(naive_persistence(test), y_test)
    print(f"{len(train)} train / {len(test)} test rows; persistence RMSLE {persistence_rmsle:.4f}; "
          f"nb_lag1 missing on {test['nb_lag1'].null_count()} test rows (Lietuva)", flush=True)

    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        if ("persistence", "-") not in done:
            writer.writerow({"feature_set": "persistence", "seed": "-",
                             **scores(naive_persistence(test), y_test, persistence_rmsle), "seconds": "0.0"})
        for seed in range(n_seeds):
            set_seed_offset(seed)
            try:
                for fs in feature_sets:
                    if (fs, str(seed)) in done:
                        continue
                    t0 = time.perf_counter()
                    row = scores(fit_xgboost(train, test, EXTRA[fs]), y_test, persistence_rmsle)
                    seconds = time.perf_counter() - t0
                    writer.writerow({"feature_set": fs, "seed": seed, **row, "seconds": f"{seconds:.1f}"})
                    f.flush()
                    print(f"  seed {seed} {fs:<10} rmsle={row['rmsle']:.4f} nonzero={row['rmsle_nonzero']:.4f} "
                          f"[{seconds:.0f}s]", flush=True)
            finally:
                set_seed_offset(0)


# =============================================================================
# Summary and chart
# =============================================================================

def summarize():
    runs = pl.read_csv(RUNS_CSV, schema_overrides={"seed": pl.String})
    order = ["persistence"] + list(EXTRA)
    summary = (
        runs.group_by("feature_set")
        .agg(pl.len().alias("n_seeds"),
             *[pl.col(m).mean().alias(f"{m}_mean") for m in ["rmsle", "skill_vs_persistence",
                                                              "rmsle_zero", "rmsle_nonzero"]],
             pl.col("rmsle").std(ddof=1).fill_null(0.0).alias("rmsle_std"),
             pl.col("rmsle_nonzero").std(ddof=1).fill_null(0.0).alias("rmsle_nonzero_std"))
        .with_columns(order=pl.col("feature_set").replace_strict({k: i for i, k in enumerate(order)}))
        .sort("order").drop("order")
    )
    summary.write_csv(SUMMARY_CSV)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=200):
        print(summary)
    if SEED_SUMMARY.exists():
        ref = pl.read_csv(SEED_SUMMARY).filter((pl.col("dataset") == "nvsc") & (pl.col("method") == "XGBoost"))
        base = summary.filter(pl.col("feature_set") == "base")
        if ref.height and base.height:
            print(f"base vs seed_summary XGBoost (should match): {base['rmsle_mean'].item():.4f} "
                  f"(n={base['n_seeds'].item()}) vs {ref['mean'].item():.4f} (n={ref['n_seeds'].item()})")
    return summary


def plot(summary):
    sets = [s for s in EXTRA if s in summary["feature_set"].to_list()]
    pers = summary.filter(pl.col("feature_set") == "persistence")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in [(axes[0], "rmsle", "all test rows"),
                              (axes[1], "rmsle_nonzero", "rows with at least one case")]:
        rows = [summary.filter(pl.col("feature_set") == s).row(0, named=True) for s in sets]
        means = [r[f"{metric}_mean"] for r in rows]
        stds = [r[f"{metric}_std"] for r in rows]
        x = np.arange(len(sets))
        ax.bar(x, means, 0.6, color=["#93c5fd", "#60a5fa", "#2563eb", "#1e3a8a"][:len(sets)])
        ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="#374151", capsize=3, linewidth=1)
        for xi, m, s in zip(x, means, stds):
            ax.text(xi, m + s, f"{m:.4f}", ha="center", va="bottom", fontsize=8, color="#111827")
        if pers.height:
            p = pers[f"{metric}_mean"].item()
            ax.axhline(p, color="#6b7280", linestyle="--", linewidth=1.2, label=f"persistence {p:.3f}")
            ax.legend(loc="upper right", fontsize=8, frameon=False)
        lo = min(means) - 4 * max(max(stds), 0.002)
        ax.set_ylim(max(0, lo), max(means + ([pers[f"{metric}_mean"].item()] if pers.height else [])) * 1.04)
        ax.set_xticks(x, sets)
        ax.set_title(f"XGBoost on NVSC, {title}", fontsize=10)
        ax.set_ylabel("test RMSLE (lower is better; axis does not start at 0)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
    n = summary.filter(pl.col("feature_set") != "persistence")["n_seeds"].max()
    fig.suptitle(f"NVSC: neighbour and diagnosis-wide features, mean of {n} seeds, error bar = 1 std", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"wrote {PLOT_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--feature-sets", nargs="+", choices=list(EXTRA), default=list(EXTRA))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(args.seeds, args.feature_sets)
    if not RUNS_CSV.exists():
        sys.exit(f"{RUNS_CSV} not found: run without --plot-only first")
    plot(summarize())


if __name__ == "__main__":
    main()
