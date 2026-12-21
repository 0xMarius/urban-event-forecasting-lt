"""
KET change-target experiment: does predicting the month-over-month change
instead of the level close the gap to persistence?
==========================================================================
On KET, persistence (0.485 RMSLE, article) beats XGBoost (0.531 +- 0.015).
Hypothesis: tree models cannot predict outside the target range they saw in
training. When a label drifts to a level it never reached in the training
months, a level-target XGBoost is pulled back toward old levels, while
persistence follows the drift for free.

Two targets, everything else identical (features, rows, split, hyperparameters):
  level : y = log1p(count)                      pred = expm1(f(x))
  delta : y = log1p(count) - log1p(lag1)        pred = expm1(log1p(lag1) + f(x))
With the delta target, f(x) = 0 is exactly persistence, so a model only has to
learn the correction to it, and that correction stays in a range seen in training
even when the level does not.

Models: XGBoost, the embedding MLP, TabNet and FT-Transformer, with the settings
of ket_forecast.py (the regularized MLP is left out). TabNet keeps the
hyperparameters tuned for the level target (TABNET_PARAMS); nothing is retuned
for the delta target. TabNet and FT-Transformer use CUDA when available, as in
the saved seed runs. The level rows should reproduce
results_local/seeds/seed_summary.csv; the script prints that check at the end.

Each test row is also flagged by whether its actual log1p(count) lies outside
the label's train range. RMSLE is reported separately on those rows, which
tests the hypothesis directly: the delta target should help most there.

Rows are appended to results_local/ket_delta/runs.csv as each run finishes; a
rerun skips the (granularity, model, target, seed) cells already there.

Run from the repository root:
    uv run python src/ket_delta_target.py                     # 5 seeds, both granularities
    uv run python src/ket_delta_target.py --seeds 1 --granularity article
    uv run python src/ket_delta_target.py --models TabNet FT-Transformer
    uv run python src/ket_delta_target.py --plot-only         # summary + chart from runs.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import polars as pl
import xgboost as xgb

if __package__:
    from .ket_forecast import (
        ARTICLE_EMBED_DIM, FEATURE_COLS, GRANULARITIES, TABNET_PARAMS, EmbeddingMLPRegressor,
        add_features, load_panel, mae, naive_persistence, rmse, rmsle, time_split,
    )
    from .tabnet_model import train_tabnet
    from .ft_transformer_model import train_ft_transformer
    from .seeding import XGB_N_JOBS, offset_seed, set_seed_offset
else:  # direct execution: python src/ket_delta_target.py
    from ket_forecast import (
        ARTICLE_EMBED_DIM, FEATURE_COLS, GRANULARITIES, TABNET_PARAMS, EmbeddingMLPRegressor,
        add_features, load_panel, mae, naive_persistence, rmse, rmsle, time_split,
    )
    from tabnet_model import train_tabnet
    from ft_transformer_model import train_ft_transformer
    from seeding import XGB_N_JOBS, offset_seed, set_seed_offset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Lithuanian labels on a cp1252 console

OUT_DIR = Path("results_local/ket_delta")
RUNS_CSV = OUT_DIR / "runs.csv"
SUMMARY_CSV = OUT_DIR / "summary.csv"
PLOT_PATH = OUT_DIR / "ket_delta_target.png"
SEED_SUMMARY = Path("results_local/seeds/seed_summary.csv")

TARGETS = ["level", "delta"]
MODELS = ["XGBoost", "Embedding MLP", "TabNet", "FT-Transformer"]
CSV_COLUMNS = ["granularity", "model", "target", "seed", "rmsle", "mae", "rmse",
               "skill_vs_persistence", "rmsle_in_range", "rmsle_out_of_range",
               "n_test", "n_out_of_range", "seconds"]

# Same settings as ket_forecast.fit_xgboost; the level rows check that they match.
XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist")


# =============================================================================
# Target transform
# =============================================================================

def encode_target(count, lag1, target):
    """Training target on the log1p scale."""
    y = np.log1p(np.asarray(count, dtype=float))
    if target == "level":
        return y
    if target == "delta":
        return y - np.log1p(np.asarray(lag1, dtype=float))
    raise ValueError(f"unknown target: {target}")


def decode_target(f, lag1, target):
    """Model output back to non-negative counts."""
    f = np.asarray(f, dtype=float)
    if target == "level":
        log_pred = f
    elif target == "delta":
        log_pred = np.log1p(np.asarray(lag1, dtype=float)) + f
    else:
        raise ValueError(f"unknown target: {target}")
    return np.clip(np.expm1(log_pred), 0, None)


# =============================================================================
# Models (same inputs and settings as ket_forecast.py, target swapped)
# =============================================================================

def fit_xgboost(train, test, target):
    cols = FEATURE_COLS + ["label_id"]
    model = xgb.XGBRegressor(**XGB_PARAMS, random_state=offset_seed(42), n_jobs=XGB_N_JOBS)
    model.fit(train.select(cols).to_numpy(), encode_target(train["count"], train["lag1"], target))
    return decode_target(model.predict(test.select(cols).to_numpy()), test["lag1"], target)


def fit_embedding_mlp(train, test, label_ids, target):
    x_train_raw = train.select(FEATURE_COLS).to_numpy()
    mu, sigma = x_train_raw.mean(axis=0), x_train_raw.std(axis=0)
    sigma[sigma == 0] = 1.0
    x_train = (x_train_raw - mu) / sigma
    x_test = (test.select(FEATURE_COLS).to_numpy() - mu) / sigma

    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8  # ket_forecast.fit_embedding_mlp rule
    model = EmbeddingMLPRegressor(n_labels=len(label_ids), n_continuous=len(FEATURE_COLS), embed_dim=embed_dim)
    model.fit(train["label_id"].to_numpy(), x_train,
              encode_target(train["count"], train["lag1"], target), print_every=0)
    return decode_target(model.predict(test["label_id"].to_numpy(), x_test), test["lag1"], target)


def fit_tabnet(train, test, label_ids, granularity, target):
    """ket_forecast.fit_tabnet with the target swapped."""
    x_train_raw = train.select(FEATURE_COLS).to_numpy()
    mu, sigma = x_train_raw.mean(axis=0), x_train_raw.std(axis=0)
    sigma[sigma == 0] = 1.0
    x_train = np.concatenate([(x_train_raw - mu) / sigma, train["label_id"].to_numpy().reshape(-1, 1)], axis=1)
    x_test = np.concatenate([(test.select(FEATURE_COLS).to_numpy() - mu) / sigma,
                             test["label_id"].to_numpy().reshape(-1, 1)], axis=1)
    embed_dim = ARTICLE_EMBED_DIM if len(label_ids) <= 40 else 8
    f, _ = train_tabnet(
        x_train.astype(np.float32), encode_target(train["count"], train["lag1"], target), x_test.astype(np.float32),
        cat_idxs=[len(FEATURE_COLS)], cat_dims=[len(label_ids)], cat_emb_dim=[embed_dim],
        task="regression", train_times=train["period"].to_numpy(), params=TABNET_PARAMS[granularity],
    )
    return decode_target(f, test["lag1"], target)


def fit_ft_transformer(train, test, label_ids, target):
    """ket_forecast.fit_ft_transformer with the target swapped."""
    f, _ = train_ft_transformer(
        train.select(FEATURE_COLS).to_numpy(), encode_target(train["count"], train["lag1"], target),
        test.select(FEATURE_COLS).to_numpy(),
        train.select("label_id").to_numpy(), test.select("label_id").to_numpy(),
        cat_dims=[len(label_ids)], task="regression", train_times=train["period"].to_numpy(),
    )
    pred = decode_target(f.astype(np.float64), test["lag1"], target)
    if not np.isfinite(pred).all():
        raise FloatingPointError("FT-Transformer count predictions overflowed")
    return pred


def predict(name, train, test, label_ids, target, granularity):
    if name == "XGBoost":
        return fit_xgboost(train, test, target)
    if name == "Embedding MLP":
        return fit_embedding_mlp(train, test, label_ids, target)
    if name == "TabNet":
        return fit_tabnet(train, test, label_ids, granularity, target)
    if name == "FT-Transformer":
        return fit_ft_transformer(train, test, label_ids, target)
    raise ValueError(f"unknown model: {name}")


# =============================================================================
# Out-of-range diagnostic
# =============================================================================

def out_of_range_mask(train, test):
    """True where the test row's log1p(count) lies outside its label's train min..max."""
    bounds = train.group_by("label").agg(
        lo=pl.col("count").log1p().min(), hi=pl.col("count").log1p().max())
    joined = test.select("label", "count").join(bounds, on="label", how="left", maintain_order="left")
    y = joined["count"].log1p()
    outside = (y < joined["lo"]) | (y > joined["hi"]) | joined["lo"].is_null()
    return outside.to_numpy()


def scores(pred, y_true, outside, persistence_rmsle):
    def masked(mask):
        return rmsle(pred[mask], y_true[mask]) if mask.any() else float("nan")

    value = rmsle(pred, y_true)
    return {
        "rmsle": value, "mae": mae(pred, y_true), "rmse": rmse(pred, y_true),
        "skill_vs_persistence": 1.0 - value / persistence_rmsle,
        "rmsle_in_range": masked(~outside), "rmsle_out_of_range": masked(outside),
        "n_test": len(y_true), "n_out_of_range": int(outside.sum()),
    }


# =============================================================================
# Runner
# =============================================================================

def finished_cells(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["granularity"], r["model"], r["target"], r["seed"]) for r in csv.DictReader(f)}


def run_experiment(granularities, n_seeds, models=MODELS):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RUNS_CSV.exists() or RUNS_CSV.stat().st_size == 0
    done = finished_cells(RUNS_CSV)

    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()

        def write(row):
            writer.writerow(row)
            f.flush()

        for granularity in granularities:
            print(f"\n=== KET {granularity} ===", flush=True)
            panel, labels = load_panel(granularity=granularity,
                                       min_total=GRANULARITIES[granularity]["min_total"])
            features, label_ids = add_features(panel, labels, granularity=granularity)
            train, test = time_split(features)
            y_test = test["count"].to_numpy().astype(float)
            outside = out_of_range_mask(train, test)
            print(f"test rows outside their label's train range: {outside.sum()} / {len(outside)}", flush=True)

            persistence = naive_persistence(test)
            persistence_rmsle = rmsle(persistence, y_test)
            if (granularity, "persistence", "-", "-") not in done:
                write({"granularity": granularity, "model": "persistence", "target": "-", "seed": "-",
                       **scores(persistence, y_test, outside, persistence_rmsle), "seconds": "0.0"})

            for seed in range(n_seeds):
                set_seed_offset(seed)
                try:
                    for model in models:
                        for target in TARGETS:
                            if (granularity, model, target, str(seed)) in done:
                                continue
                            t0 = time.perf_counter()
                            pred = predict(model, train, test, label_ids, target, granularity)
                            row = scores(pred, y_test, outside, persistence_rmsle)
                            seconds = time.perf_counter() - t0
                            write({"granularity": granularity, "model": model, "target": target,
                                   "seed": seed, **row, "seconds": f"{seconds:.1f}"})
                            print(f"  seed {seed} {model:<14} {target:<5} rmsle={row['rmsle']:.4f} "
                                  f"out-of-range={row['rmsle_out_of_range']:.4f} [{seconds:.1f}s]", flush=True)
                finally:
                    set_seed_offset(0)


# =============================================================================
# Summary, reproduction check, chart
# =============================================================================

METRICS = ["rmsle", "skill_vs_persistence", "rmsle_in_range", "rmsle_out_of_range"]


def summarize():
    runs = pl.read_csv(RUNS_CSV, schema_overrides={"seed": pl.String})
    summary = (
        runs.group_by(["granularity", "model", "target"], maintain_order=True)
        .agg(pl.len().alias("n_seeds"),
             *[pl.col(m).mean().alias(f"{m}_mean") for m in METRICS],
             pl.col("rmsle").std(ddof=1).fill_null(0.0).alias("rmsle_std"),
             pl.col("n_out_of_range").first(), pl.col("n_test").first())
        .sort(["granularity", "model", "target"])
    )
    summary.write_csv(SUMMARY_CSV)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=200):
        print(summary)
    print(f"wrote {SUMMARY_CSV}")
    check_reproduction(summary)
    return summary


def check_reproduction(summary):
    """The level rows use the same code path as the 5-seed main run, so they should match it."""
    if not SEED_SUMMARY.exists():
        return
    ref = pl.read_csv(SEED_SUMMARY).filter(pl.col("dataset") == "ket")
    print("\nlevel target vs results_local/seeds/seed_summary.csv (same seeds should match):")
    for r in summary.filter(pl.col("target").is_in(["level", "-"])).iter_rows(named=True):
        method = r["model"]
        match = ref.filter((pl.col("group") == r["granularity"]) & (pl.col("method") == method))
        if match.height:
            m = match.row(0, named=True)
            print(f"  {r['granularity']:<8} {method:<14} here {r['rmsle_mean']:.4f} (n={r['n_seeds']})  "
                  f"seed_summary {m['mean']:.4f} (n={m['n_seeds']})")


# Project palette (main.py METHOD_COLORS): persistence gray, XGBoost blue, Embedding MLP red,
# TabNet purple, FT-Transformer amber.
# The level bar is a light hatched tint of the model hue, the delta bar the full hue.
MODEL_COLORS = {"XGBoost": "#2563eb", "Embedding MLP": "#dc2626", "TabNet": "#9333ea", "FT-Transformer": "#f59e0b"}
TINTS = {"XGBoost": "#bfdbfe", "Embedding MLP": "#fecaca", "TabNet": "#e9d5ff", "FT-Transformer": "#fde68a"}


def plot(summary):
    granularities = [g for g in GRANULARITIES if g in summary["granularity"].unique().to_list()]
    present = set(summary["model"].to_list())
    models = [m for m in MODELS if m in present]
    fig, axes = plt.subplots(len(granularities), 1, figsize=(2.6 * len(models) + 1, 4.2 * len(granularities)),
                             squeeze=False)
    width = 0.36
    for ax, granularity in zip(axes[:, 0], granularities):
        rows = summary.filter(pl.col("granularity") == granularity)
        pers = rows.filter(pl.col("model") == "persistence")["rmsle_mean"]
        for i, model in enumerate(models):
            for j, target in enumerate(TARGETS):
                r = rows.filter((pl.col("model") == model) & (pl.col("target") == target))
                if not r.height:
                    continue
                mean, std = r["rmsle_mean"].item(), r["rmsle_std"].item()
                x = i + (j - 0.5) * width
                ax.bar(x, mean, width * 0.94, yerr=std, capsize=3, ecolor="#374151",
                       color=MODEL_COLORS[model] if target == "delta" else TINTS[model],
                       hatch=None if target == "delta" else "//", edgecolor=MODEL_COLORS[model], linewidth=0.8)
                ax.text(x, mean + std, f"{mean:.3f}", ha="center", va="bottom", fontsize=8, color="#111827")
                ax.text(x, 0.01, target, ha="center", va="bottom", fontsize=8,
                        color="white" if target == "delta" else "#111827")
        handles = [Patch(facecolor="#e5e7eb", edgecolor="#6b7280", hatch="//", label="level target"),
                   Patch(facecolor="#6b7280", edgecolor="#6b7280", label="delta target")]
        if pers.len():
            handles.append(ax.axhline(pers.item(), color="#6b7280", linestyle="--", linewidth=1.2,
                                      label=f"persistence {pers.item():.3f}"))
        ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
        ax.set_xticks(range(len(models)), models)
        ax.set_title(f"KET {granularity}", fontsize=10)
        ax.set_ylabel("test RMSLE (lower is better)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
    n = summary.filter(pl.col("model") != "persistence")["n_seeds"].max()
    fig.suptitle(f"KET: level vs change (delta) target, mean of {n} seeds, error bar = 1 std", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"wrote {PLOT_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--seeds", type=int, default=5, help="seed offsets 0..N-1 (default 5)")
    parser.add_argument("--granularity", nargs="+", choices=list(GRANULARITIES), default=list(GRANULARITIES))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--plot-only", action="store_true", help="summarize and plot the existing runs.csv")
    args = parser.parse_args()

    if not args.plot_only:
        run_experiment(args.granularity, args.seeds, args.models)
    if not RUNS_CSV.exists():
        sys.exit(f"{RUNS_CSV} not found: run without --plot-only first")
    plot(summarize())


if __name__ == "__main__":
    main()
