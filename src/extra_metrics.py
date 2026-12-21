"""
MASE and zero / non-zero scores for every method with saved test predictions.
============================================================================
RMSLE alone hides two things: how the panels compare with each other, and,
on sparse panels (NVSC is 90% zeros), whether a model wins on the zero rows or
on the rows with cases. This script adds:

  mase           mean absolute scaled error (Hyndman & Koehler 2006): |error|
                 divided by the series' in-sample naive MAE, i.e. the mean
                 absolute month-to-month change over its training months.
                 Series that never change in training have no scale and are
                 left out; mase_excluded_share says which share of test rows that is.
  rel_mae        MAE / persistence MAE over all test rows (no exclusions).
  rmsle_zero     RMSLE on test rows whose actual count is 0,
  rmsle_nonzero  and on rows with at least one case / event / offence.

Predictions come from results_local/predictions/ (src/prediction_store.py).
The classical, hhh4 (NVSC) and pretrained scripts write theirs; this script adds the naive
baselines and two trained models at the default seed (offset 0): XGBoost and
the Embedding MLP, through the pipelines' own fit functions. TabNet and
FT-Transformer are not included.

Run from the repository root (do not set OMP_NUM_THREADS=1, see HANDOFF.md):
    uv run python src/extra_metrics.py                  # fit missing models, then score
    uv run python src/extra_metrics.py --score-only     # score what is saved
Writes results_local/extra_metrics/{metrics.csv, mase.png, zero_nonzero.png}.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if __package__:
    from . import bpc_forecast, ket_forecast, nvsc_forecast
    from .count_panel import mae, rmsle, time_split
    from .prediction_store import PRED_DIR, load_predictions, save_predictions
    from .seeding import set_seed_offset
else:  # direct execution: python src/extra_metrics.py
    import bpc_forecast
    import ket_forecast
    import nvsc_forecast
    from count_panel import mae, rmsle, time_split
    from prediction_store import PRED_DIR, load_predictions, save_predictions
    from seeding import set_seed_offset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Lithuanian labels on a cp1252 console

OUT_DIR = Path("results_local/extra_metrics")
METRICS_CSV = OUT_DIR / "metrics.csv"
PANEL_ORDER = ["bpc_category", "bpc_leaf", "ket_article", "ket_part", "nvsc"]
SEED_DIR = Path("results_local/seeds")


# =============================================================================
# Panels with the pipelines' own features, split and model fitters
# =============================================================================

def load(name):
    """(raw panel, train, test, keys, {method: fitter}) for one panel."""
    if name.startswith("bpc"):
        g = bpc_forecast.GRANULARITIES[name.split("_")[1]]
        panel, cats, munis = bpc_forecast.load_panel(label_col=g["label_col"], min_category_total=g["min_total"])
        feats, muni_ids, cat_ids = bpc_forecast.add_features(panel, cats, munis, label_col=g["label_col"])
        train, test = time_split(feats)
        fitters = {"series-mean": lambda: bpc_forecast.naive_series_mean(train, test),
                   "XGBoost": lambda: bpc_forecast.fit_xgboost(train, test)[0],
                   "Embedding MLP": lambda: bpc_forecast.fit_embedding_mlp(train, test, muni_ids, cat_ids)[0]}
        return panel, train, test, ["savivaldybe", "category"], fitters
    if name.startswith("ket"):
        granularity = name.split("_")[1]
        g = ket_forecast.GRANULARITIES[granularity]
        panel, labels = ket_forecast.load_panel(granularity=granularity, min_total=g["min_total"])
        feats, label_ids = ket_forecast.add_features(panel, labels, granularity=granularity)
        train, test = time_split(feats)
        fitters = {"series-mean": lambda: ket_forecast.naive_series_mean(train, test),
                   "XGBoost": lambda: ket_forecast.fit_xgboost(train, test)[0],
                   "Embedding MLP": lambda: ket_forecast.fit_embedding_mlp(train, test, label_ids)[0]}
        return panel, train, test, ["label"], fitters
    if name == "nvsc":
        panel, diagnoses, munis = nvsc_forecast.load_panel()
        feats, muni_ids, diag_ids = nvsc_forecast.add_features(panel, diagnoses, munis)
        train, test = time_split(feats)
        train, test = nvsc_forecast.add_seasonal_profile(train, test)
        fitters = {"series-mean": lambda: nvsc_forecast.naive_series_mean(train, test),
                   "seasonal": lambda: nvsc_forecast.naive_seasonal(test),
                   "XGBoost": lambda: nvsc_forecast.fit_xgboost(train, test)[0],
                   "Embedding MLP": lambda: nvsc_forecast.fit_embedding_mlp(train, test, muni_ids, diag_ids)[0]}
        return panel, train, test, ["savivaldybe", "diagnosis"], fitters
    raise ValueError(name)


def check_seed0(name, method, value):
    """The default-seed run should reproduce results_local/seeds/<dataset>_s0.json."""
    import json
    dataset, group = {"bpc_category": ("bpc", "category"), "bpc_leaf": ("bpc", "leaf"),
                      "ket_article": ("ket", "article"), "ket_part": ("ket", "part"),
                      "nvsc": ("nvsc", "diagnosis-count")}[name]
    path = SEED_DIR / f"{dataset}_s0.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8")).get(group, {}).get(method)
        if saved is not None:
            flag = "ok" if abs(saved - value) < 5e-4 else "DIFFERS"
            print(f"    {method}: {value:.4f} vs saved seed 0 {saved:.4f} [{flag}]", flush=True)


def fit_missing(name):
    panel, train, test, keys, fitters = load(name)
    saved = load_predictions(name)
    y = test["count"].to_numpy().astype(float)
    if "persistence" not in saved:
        save_predictions(name, "persistence", test, test["lag1"].to_numpy().astype(float), keys)
    set_seed_offset(0)
    for method, fit in fitters.items():
        if method in saved:
            continue
        print(f"  {name}: fitting {method}", flush=True)
        pred = np.asarray(fit(), dtype=float)
        save_predictions(name, method, test, pred, keys)
        check_seed0(name, method, rmsle(pred, y))
    return panel, test, keys


# =============================================================================
# Metrics
# =============================================================================

def naive_scale(panel, keys, split_period):
    """Per series: mean |y_t - y_{t-1}| over its training months (MASE denominator)."""
    # cast first: KET counts are unsigned, where a negative step would wrap around
    return (
        panel.filter(pl.col("period") < split_period).drop_nulls("count").sort(keys + ["period"])
        .with_columns(pl.col("count").cast(pl.Float64))
        .with_columns(step=(pl.col("count") - pl.col("count").shift(1).over(keys)).abs())
        .group_by(keys).agg(scale=pl.col("step").mean())
    )


def score_panel(name, panel, test, keys):
    preds = load_predictions(name)
    base = test.select(keys + ["period", "count"]).join(
        naive_scale(panel, keys, test["period"].min()), on=keys, how="left", maintain_order="left")
    y = base["count"].to_numpy().astype(float)
    scale = base["scale"].fill_null(0.0).to_numpy()
    has_scale = scale > 0
    zero = y == 0
    pers = preds["persistence"]
    rows = []
    for method, df in preds.items():
        pred = base.join(df, on=keys + ["period"], how="left", maintain_order="left")["pred"]
        if pred.null_count():
            print(f"  {name} {method}: {pred.null_count()} test rows without a prediction, skipped")
            continue
        p = pred.to_numpy().astype(float)
        p_pers = base.join(pers, on=keys + ["period"], how="left", maintain_order="left")["pred"].to_numpy()
        err = np.abs(p - y)
        rows.append({
            "panel": name, "method": method, "rmsle": rmsle(p, y), "mae": mae(p, y),
            "mase": float(np.mean(err[has_scale] / scale[has_scale])) if has_scale.any() else float("nan"),
            "mase_excluded_share": float(1 - has_scale.mean()),
            "rel_mae": mae(p, y) / mae(p_pers, y),
            "rmsle_zero": rmsle(p[zero], y[zero]) if zero.any() else float("nan"),
            "rmsle_nonzero": rmsle(p[~zero], y[~zero]) if (~zero).any() else float("nan"),
            "zero_share": float(zero.mean()), "n_test": len(y),
        })
    return rows


# =============================================================================
# Charts
# =============================================================================

KIND = {"persistence": "naive", "series-mean": "naive", "seasonal": "naive",
        "AutoETS": "classical", "Croston": "classical", "TSB": "classical",
        "XGBoost": "trained", "Embedding MLP": "trained"}
KIND_COLORS = {"naive": "#9ca3af", "classical": "#0d9488", "trained": "#2563eb", "pretrained": "#9333ea"}


def kind(method):
    if method.startswith("hhh4"):
        return "classical"
    return KIND.get(method, "pretrained" if method.startswith(("Chronos", "TimesFM")) else "naive")


def plot_mase(metrics):
    panels = [p for p in PANEL_ORDER if p in metrics["panel"].to_list()]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.3 * len(panels) + 0.6), squeeze=False)
    for ax, name in zip(axes[:, 0], panels):
        m = metrics.filter(pl.col("panel") == name).sort("mase")
        y = np.arange(m.height)
        ax.barh(y, m["mase"], height=0.7, color=[KIND_COLORS[kind(x)] for x in m["method"]])
        for yi, v in zip(y, m["mase"]):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color="#111827")
        ax.axvline(1.0, color="#6b7280", linestyle=":", linewidth=1)
        ax.set_yticks(y, m["method"].to_list(), fontsize=8)
        ax.invert_yaxis()
        excl = m["mase_excluded_share"][0]
        ax.set_title(f"{name.replace('_', ' ')}  (MASE leaves out {excl:.0%} of test rows: "
                     f"series with no change in training)", fontsize=9, loc="left")
        ax.set_xlim(0, float(m["mase"].max()) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel("MASE (lower is better; 1 = in-sample naive error)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in KIND_COLORS.values()]
    fig.legend(handles, ["naive", "classical", "trained (seed 0)", "pretrained, zero-shot"],
               loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_DIR / "mase.png", dpi=150)
    plt.close(fig)


def plot_zero_nonzero(metrics):
    panels = [p for p in PANEL_ORDER if p in metrics["panel"].to_list()
              and metrics.filter(pl.col("panel") == p)["zero_share"][0] >= 0.3]
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.6 * len(panels) + 0.6), squeeze=False)
    for ax, name in zip(axes[:, 0], panels):
        m = metrics.filter(pl.col("panel") == name).sort("rmsle")
        y = np.arange(m.height)
        ax.barh(y - 0.18, m["rmsle_zero"], height=0.34, color="#cbd5e1", label="actual = 0")
        ax.barh(y + 0.18, m["rmsle_nonzero"], height=0.34, color="#334155", label="actual >= 1")
        for yi, a, b in zip(y, m["rmsle_zero"], m["rmsle_nonzero"]):
            ax.text(a + 0.01, yi - 0.18, f"{a:.3f}", va="center", fontsize=7, color="#111827")
            ax.text(b + 0.01, yi + 0.18, f"{b:.3f}", va="center", fontsize=7, color="#111827")
        ax.set_yticks(y, m["method"].to_list(), fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{name.replace('_', ' ')}  ({m['zero_share'][0]:.0%} of test rows are 0; "
                     f"sorted by overall RMSLE)", fontsize=9, loc="left")
        ax.set_xlim(0, float(max(m["rmsle_zero"].max(), m["rmsle_nonzero"].max())) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel("test RMSLE on that subset (lower is better)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_DIR / "zero_nonzero.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--panels", nargs="+", choices=PANEL_ORDER, default=PANEL_ORDER)
    parser.add_argument("--score-only", action="store_true", help="do not fit missing naive/trained predictions")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.panels:
        print(f"\n=== {name} ===", flush=True)
        if args.score_only:
            panel, _, test, keys, _ = load(name)
        else:
            panel, test, keys = fit_missing(name)
        rows += score_panel(name, panel, test, keys)
    metrics = pl.DataFrame(rows)
    metrics.write_csv(METRICS_CSV)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=220):
        print(metrics.drop("n_test").sort(["panel", "rmsle"]))
    plot_mase(metrics)
    plot_zero_nonzero(metrics)
    print(f"wrote {METRICS_CSV}, {OUT_DIR / 'mase.png'}, {OUT_DIR / 'zero_nonzero.png'} "
          f"(predictions in {PRED_DIR})")


if __name__ == "__main__":
    main()
