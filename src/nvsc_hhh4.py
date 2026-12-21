"""
Endemic-epidemic (hhh4) baseline for NVSC, the standard surveillance model for
counts by region and disease (Held, Höhle & Hofmann 2005; Paul & Held 2011).
==========================================================================
One negative-binomial model per diagnosis across the 61 municipalities:

    mu[t, i] = exp(endemic) + exp(ar) * y[t-1, i] + exp(ne) * sum_j w[i, j] * y[t-1, j]

with a seasonal endemic part and a random intercept per municipality, the
municipality's own previous month, and its neighbours' previous month (row-
normalised adjacency from resources/lt_municipality_adjacency.csv). Fitted by
src/r/nvsc_hhh4.R with the R package surveillance; see that file for the full
specification and fallbacks.

Protocol as everywhere else: parameters estimated on the training months only,
each test month forecast one step ahead from the actual previous month with the
parameters fixed; scored on the NVSC pipeline's test rows.

Three point forecasts from the fitted distribution, all saved:
  hhh4 log-optimal  expm1(E[log1p Y]); the point that minimises RMSLE (primary)
  hhh4 median       minimises absolute error
  hhh4 mean         the model's conditional mean

Needs R >= 4.4 with the surveillance package. Rscript is taken from $RSCRIPT, then
PATH, then the per-user install at %LOCALAPPDATA%/Programs/R/R-*/bin.

Run from the repository root:
    uv run python src/nvsc_hhh4.py                # fit in R (a few minutes), score, save
    uv run python src/nvsc_hhh4.py --score-only   # rescore cache/nvsc_hhh4/predictions.csv
    uv run python src/nvsc_hhh4.py --plot-only    # redraw the charts only
Writes results_local/nvsc_hhh4/{results.csv, fits.csv, per_diagnosis.csv} and the charts
rmsle.png (hhh4 against the other NVSC methods, overall and on zero / non-zero rows),
level_shift.png (national totals, actual vs hhh4, six largest diagnoses) and
skill_vs_level.png (per diagnosis: hhh4 minus persistence RMSLE against the test/train level
ratio). Predictions go to results_local/predictions/nvsc/ (src/prediction_store.py); the
comparison chart reads the other methods from there.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if __package__:
    from .nvsc_forecast import add_features, load_panel, naive_persistence, rmsle, time_split
    from .count_panel import mae
    from .prediction_store import load_predictions, save_predictions
else:  # direct execution: python src/nvsc_hhh4.py
    from nvsc_forecast import add_features, load_panel, naive_persistence, rmsle, time_split
    from count_panel import mae
    from prediction_store import load_predictions, save_predictions

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Lithuanian labels on a cp1252 console

R_SCRIPT = Path("src/r/nvsc_hhh4.R")
WORK_DIR = Path("cache/nvsc_hhh4")
OUT_DIR = Path("results_local/nvsc_hhh4")
KEYS = ["savivaldybe", "diagnosis"]
POINTS = {"logopt": "hhh4 log-optimal", "median": "hhh4 median", "mean": "hhh4 mean"}


def find_rscript():
    env = os.environ.get("RSCRIPT")
    if env:
        return env
    on_path = shutil.which("Rscript")
    if on_path:
        return on_path
    local = sorted(glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "R", "R-*", "bin",
                                          "Rscript.exe")))
    if local:
        return local[-1]
    sys.exit("Rscript not found: install R and the surveillance package, or set RSCRIPT")


def prepare():
    panel, diagnoses, municipalities = load_panel()
    features, _, _ = add_features(panel, diagnoses, municipalities)
    _, test = time_split(features)
    split = int(test["period"].min())
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    panel.select(KEYS + ["period", "count"]).write_csv(WORK_DIR / "panel.csv")
    return test, split


def fit_in_r(split):
    rscript = find_rscript()
    print(f"running {R_SCRIPT} with {rscript}", flush=True)
    t0 = time.perf_counter()
    subprocess.run([rscript, str(R_SCRIPT), str(WORK_DIR), str(split)], check=True)
    print(f"R finished in {time.perf_counter() - t0:.0f}s", flush=True)


def score(test):
    preds = pl.read_csv(WORK_DIR / "predictions.csv", encoding="utf8", null_values=["NA"])
    joined = test.select(KEYS + ["period", "count", "lag1"]).join(
        preds, on=KEYS + ["period"], how="left", maintain_order="left")
    missing = joined["mean"].null_count()
    if missing:
        sys.exit(f"{missing} test rows have no hhh4 prediction")
    y = joined["count"].to_numpy().astype(float)
    zero = y == 0
    persistence = naive_persistence(test)
    pers_rmsle, pers_mae = rmsle(persistence, y), mae(persistence, y)
    rows = []
    for col, method in POINTS.items():
        p = np.clip(joined[col].to_numpy().astype(float), 0, None)
        save_predictions("nvsc", method, test, p, KEYS)
        value = rmsle(p, y)
        rows.append({"method": method, "rmsle": value, "skill_vs_persistence": 1 - value / pers_rmsle,
                     "mae": mae(p, y), "rel_mae": mae(p, y) / pers_mae,
                     "rmsle_zero": rmsle(p[zero], y[zero]), "rmsle_nonzero": rmsle(p[~zero], y[~zero])})
    rows.append({"method": "persistence", "rmsle": pers_rmsle, "skill_vs_persistence": 0.0, "mae": pers_mae,
                 "rel_mae": 1.0, "rmsle_zero": rmsle(persistence[zero], y[zero]),
                 "rmsle_nonzero": rmsle(persistence[~zero], y[~zero])})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = pl.DataFrame(rows)
    results.write_csv(OUT_DIR / "results.csv")
    fits = pl.read_csv(WORK_DIR / "fits.csv", encoding="utf8", null_values=["NA"])
    fits.write_csv(OUT_DIR / "fits.csv")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=200):
        print(results)
        print(fits.group_by("status").agg(pl.len().alias("diagnoses"), pl.col("n_train_cases").sum()))
        fitted = fits.filter(pl.col("status") != "persistence")
        print("median over fitted diagnoses: exp(ar) {:.3f}, exp(ne) {:.3f}, endemic share {:.3f}".format(
            float(np.exp(fitted["ar"].median())), float(np.exp(fitted["ne"].drop_nulls().median())),
            float(fitted["endemic_share"].median())))
    print(f"wrote {OUT_DIR / 'results.csv'}, {OUT_DIR / 'fits.csv'}")


# ---------------------------------------------------------------- charts
KIND_COLORS = {"naive": "#9ca3af", "classical": "#0d9488", "trained": "#2563eb", "pretrained": "#9333ea"}  # as extra_metrics
COMPARE = {"XGBoost": "trained", "Embedding MLP": "trained", "Chronos-3 univariate": "pretrained",
           "persistence": "naive", "TSB": "classical", "AutoETS": "classical", "hhh4 log-optimal": "classical",
           "hhh4 mean": "classical", "hhh4 median": "classical"}
STATUS_STYLE = {"full": ("#257de0", "o", "full model"), "no_ne": ("#f47230", "s", "no neighbour part"),
                "simple": ("#00b894", "^", "simple (no random effects)")}
INK, GRID = "#111827", "#e5e7eb"


def _period_dates(periods):
    p = np.asarray(periods)
    return np.array([np.datetime64(f"{(q - 1) // 12:04d}-{(q - 1) % 12 + 1:02d}") for q in p])


def _style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_comparison(test):
    y_true = test["count"].to_numpy().astype(float)
    zero = y_true == 0
    preds = load_predictions("nvsc")
    preds.setdefault("persistence", None)
    rows = []
    for method, kind in COMPARE.items():
        if method not in preds:
            continue
        if preds[method] is None:
            p = naive_persistence(test)
        else:
            p = test.select(KEYS + ["period"]).join(preds[method], on=KEYS + ["period"], how="left",
                                                    maintain_order="left")["pred"].to_numpy().astype(float)
        rows.append((method, kind, rmsle(p, y_true), rmsle(p[zero], y_true[zero]), rmsle(p[~zero], y_true[~zero])))
    rows.sort(key=lambda r: -r[2])  # best at the top of a barh
    names = [r[0] for r in rows]
    colors = [KIND_COLORS[r[1]] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.42 * len(rows) + 1.6), sharey=True)
    titles = ["all test rows", f"actual = 0 ({zero.mean():.0%} of rows)", "actual >= 1"]
    for ax, col, title in zip(axes, [2, 3, 4], titles):
        vals = [r[col] for r in rows]
        y = np.arange(len(rows))
        ax.set_xlim(0, max(vals) * 1.18)
        ax.barh(y, vals, height=0.68, color=colors)
        for yi, v in zip(y, vals):
            ax.text(v + 0.008 * ax.get_xlim()[1] / 0.5, yi, f"{v:.3f}", va="center", fontsize=8, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        pers = next(r[col] for r in rows if r[0] == "persistence")
        ax.axvline(pers, color="#6b7280", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("RMSLE (lower is better)", fontsize=9)
        ax.tick_params(labelsize=8)
        _style(ax, "x")
    axes[0].set_yticks(np.arange(len(rows)), names)
    for tick, name in zip(axes[0].get_yticklabels(), names):
        if name.startswith("hhh4"):
            tick.set_fontweight("bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in KIND_COLORS.values()]
    handles.append(plt.Line2D([], [], color="#6b7280", linestyle="--", linewidth=1))
    fig.legend(handles, list(KIND_COLORS) + ["persistence level"], loc="lower center", ncol=5, fontsize=8,
               frameon=False)
    fig.suptitle("NVSC test RMSLE: hhh4 against the other methods (one-step rolling, fixed parameters)",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(OUT_DIR / "rmsle.png", dpi=150)
    plt.close(fig)


def per_diagnosis(test, split):
    preds = pl.read_csv(WORK_DIR / "predictions.csv", encoding="utf8", null_values=["NA"])
    joined = test.select(KEYS + ["period", "count", "lag1"]).join(preds, on=KEYS + ["period"], how="left")
    panel = pl.read_csv(WORK_DIR / "panel.csv", encoding="utf8")
    periods = sorted(panel["period"].unique().to_list())
    last_train = [p for p in periods if p < split][-12:]
    train_level = (panel.filter(pl.col("period").is_in(last_train)).group_by("diagnosis")
                   .agg((pl.col("count").sum() / len(last_train)).alias("train_monthly")))
    fits = pl.read_csv(WORK_DIR / "fits.csv", encoding="utf8", null_values=["NA"])
    n_test = joined["period"].n_unique()
    sq = lambda a, b: (a.clip(0, None).log1p() - b.log1p()) ** 2  # noqa: E731
    out = (joined.group_by("diagnosis").agg(
               (sq(pl.col("logopt"), pl.col("count")).mean().sqrt()).alias("rmsle_hhh4"),
               (sq(pl.col("lag1").cast(pl.Float64), pl.col("count")).mean().sqrt()).alias("rmsle_persistence"),
               (pl.col("count").sum() / n_test).alias("test_monthly"))
           .join(train_level, on="diagnosis", how="left").join(fits, on="diagnosis", how="left")
           .with_columns(diff=pl.col("rmsle_hhh4") - pl.col("rmsle_persistence"),
                         level_ratio=(pl.col("test_monthly") + 0.5) / (pl.col("train_monthly") + 0.5))
           .sort("n_train_cases", descending=True))
    out.write_csv(OUT_DIR / "per_diagnosis.csv")
    return out, panel, preds


def plot_level_shift(diag_stats, panel, preds, split):
    top = diag_stats.filter(pl.col("status") != "persistence").head(6)
    national = panel.group_by("diagnosis", "period").agg(pl.col("count").sum())
    pred_nat = preds.group_by("diagnosis", "period").agg(pl.col("mean").sum())
    periods = sorted(panel["period"].unique().to_list())
    first = [p for p in periods if p < split][-36]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
    for ax, row in zip(axes.flat, top.iter_rows(named=True)):
        d = national.filter((pl.col("diagnosis") == row["diagnosis"]) & (pl.col("period") >= first)).sort("period")
        q = pred_nat.filter(pl.col("diagnosis") == row["diagnosis"]).sort("period")
        split_date = _period_dates([split])[0]
        ax.axvspan(split_date, _period_dates([periods[-1]])[0] + np.timedelta64(1, "M"), color="#f3f4f6", zorder=0)
        ax.plot(_period_dates(d["period"]), d["count"], color="#374151", linewidth=2, label="actual")
        ax.plot(_period_dates(q["period"]), q["mean"], color="#257de0", linewidth=2, label="hhh4 forecast (mean)")
        name = row["diagnosis"] if len(row["diagnosis"]) <= 42 else row["diagnosis"][:40] + "..."
        ax.set_title(f"{name}\nRMSLE hhh4 {row['rmsle_hhh4']:.3f} vs persistence {row['rmsle_persistence']:.3f}",
                     fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=8)
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("cases per month, all municipalities", fontsize=8)
    axes[0, 0].text(_period_dates([split])[0], axes[0, 0].get_ylim()[1] * 0.97, "  test", fontsize=8,
                    color="#6b7280", va="top")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Six largest NVSC diagnoses: national totals, last 36 training months and the test period "
                 "(grey). The forecast is summed over municipalities.", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(OUT_DIR / "level_shift.png", dpi=150)
    plt.close(fig)


def plot_skill_vs_level(diag_stats):
    fitted = diag_stats.filter(pl.col("status") != "persistence")
    d = fitted.filter(pl.col("rmsle_persistence") > 0)
    hidden = fitted.height - d.height
    better = d.filter(pl.col("diff") < 0).height
    rho = d.select(pl.corr(pl.col("level_ratio").log().abs(), pl.col("diff"), method="spearman")).item()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0, color="#6b7280", linewidth=1)
    ax.axvline(1, color="#6b7280", linewidth=1, linestyle=":")
    for status, (color, marker, label) in STATUS_STYLE.items():
        s = d.filter(pl.col("status") == status)
        if s.height:
            ax.scatter(s["level_ratio"], s["diff"], s=10 + 0.7 * np.sqrt(s["n_train_cases"].to_numpy()),
                       color=color, marker=marker, edgecolor="white", linewidth=0.8, alpha=0.9,
                       label=f"{label} ({s.height})")
    labelled = pl.concat([d.head(6), d.filter(pl.col("diff").abs() > 0.25)]).unique("diagnosis")
    for row in labelled.iter_rows(named=True):
        name = row["diagnosis"] if len(row["diagnosis"]) <= 30 else row["diagnosis"][:28] + "..."
        ax.annotate(name, (row["level_ratio"], row["diff"]), xytext=(7, 5), textcoords="offset points",
                    fontsize=7, color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5))
    ax.set_xscale("log")
    ax.set_xlabel("test level / training level (mean national cases per month: test vs last 12 training months)",
                  fontsize=9)
    ax.set_ylabel("RMSLE hhh4 minus persistence (below 0: hhh4 better)", fontsize=9)
    ax.set_title(f"Per diagnosis: hhh4 is better than persistence on {better} of {d.height}, but loses by more "
                 f"where the level moved\n(Spearman {rho:.2f} between |log level ratio| and the gap; {hidden} "
                 f"diagnoses with persistence RMSLE 0 not shown)", fontsize=9, color=INK)
    ax.tick_params(labelsize=8)
    _style(ax, "both")
    leg = ax.legend(fontsize=8, frameon=False, title="fit used (marker area ~ training cases)", title_fontsize=8,
                    loc="upper center")
    for h in leg.legend_handles:
        h.set_sizes([40])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "skill_vs_level.png", dpi=150)
    plt.close(fig)
    return rho


def plot_all(test, split):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_comparison(test)
    stats, panel, preds = per_diagnosis(test, split)
    plot_level_shift(stats, panel, preds, split)
    rho = plot_skill_vs_level(stats)
    fitted = stats.filter(pl.col("status") != "persistence")
    exact = fitted.filter(pl.col("rmsle_persistence") == 0)
    print(f"hhh4 beats persistence on {fitted.filter(pl.col('diff') < 0).height} of {fitted.height} fitted "
          f"diagnoses; Spearman(|log level ratio|, gap) {rho:.2f}; persistence exact on {exact.height} "
          f"(test cases there: {exact['test_monthly'].sum():.0f}, hhh4 gap max {exact['diff'].max():.3f})")
    print(f"wrote {OUT_DIR / 'rmsle.png'}, {OUT_DIR / 'level_shift.png'}, {OUT_DIR / 'skill_vs_level.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    test, split = prepare()
    if not (args.score_only or args.plot_only):
        fit_in_r(split)
    if not args.plot_only:
        score(test)
    plot_all(test, split)


if __name__ == "__main__":
    main()
