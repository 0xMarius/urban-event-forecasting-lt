"""
NVSC history-length experiment: does the model ranking on NVSC change when the
training history is as short as BPC's (~20 months)?
==============================================================================
The test set is fixed - the same last-20%-of-months split as nvsc_forecast.py's
main run. Only the training window varies: for each K in {12, 18, 36, 72, full}
the models are retrained on the last K distinct train periods and re-evaluated
on the same test set.

Lag features (incl. lag12) are computed on the full panel before the split, so
a K-month window still carries real lag values - only the per-diagnosis
seasonal profile (add_seasonal_profile) is re-estimated inside each window,
which is the point of the experiment: BPC never had enough history for lag12 or
a reliable seasonal prior.

Results are appended to results_local/nvsc_history/results.csv one row per
(window, model) as soon as it finishes, so an interrupted run resumes by
skipping the cells already in the CSV. A failed model (e.g. TabNet with too few
validation periods at K=12, or an FT-Transformer overflow) is recorded as
rmsle=NaN with the error in the `note` column, not retried or patched.

Run directly: `python src/nvsc_history_length.py`
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if __package__:
    from .nvsc_forecast import (
        add_features, add_seasonal_profile, fit_embedding_mlp,
        fit_ft_transformer, fit_regularized_mlp, fit_tabnet, fit_xgboost,
        load_panel, naive_persistence, naive_seasonal, naive_series_mean,
        rmsle, time_split,
    )
else:  # direct execution: python src/nvsc_history_length.py
    from nvsc_forecast import (
        add_features, add_seasonal_profile, fit_embedding_mlp,
        fit_ft_transformer, fit_regularized_mlp, fit_tabnet, fit_xgboost,
        load_panel, naive_persistence, naive_seasonal, naive_series_mean,
        rmsle, time_split,
    )

OUT_DIR = Path("results_local/nvsc_history")
RESULTS_CSV = OUT_DIR / "results.csv"
PLOT_PATH = OUT_DIR / "rmsle_by_window.png"

WINDOWS = [12, 18, 36, 72, "full"]
WINDOW_ORDER = ["12", "18", "36", "72", "full"]

CSV_COLUMNS = ["window_months", "n_train_periods", "n_train_rows", "n_test_rows",
               "model", "rmsle", "skill_vs_persistence", "seconds", "device", "note"]

# Evaluation order: the cheap baselines first (their RMSLE is also the skill
# reference), then the trained models from fastest to slowest.
MODEL_ORDER = ["persistence", "seasonal", "series_mean", "xgboost",
               "embedding_mlp", "regularized_mlp", "tabnet", "ft_transformer"]
TORCH_MODELS = {"tabnet", "ft_transformer"}  # the only models that can use the GPU


def torch_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def evaluate(name, train_k, test_k, muni_ids, diag_ids):
    """Return (predicted counts, device string) for one model on one window."""
    if name == "persistence":
        return naive_persistence(test_k), "cpu"
    if name == "seasonal":
        return naive_seasonal(test_k), "cpu"
    if name == "series_mean":
        return naive_series_mean(train_k, test_k), "cpu"
    if name == "xgboost":
        return fit_xgboost(train_k, test_k)[0], "cpu"
    if name == "embedding_mlp":
        return fit_embedding_mlp(train_k, test_k, muni_ids, diag_ids)[0], "cpu"
    if name == "regularized_mlp":
        return fit_regularized_mlp(train_k, test_k, muni_ids, diag_ids)[0], "cpu"
    if name == "tabnet":
        return fit_tabnet(train_k, test_k, muni_ids, diag_ids)[0], torch_device()
    if name == "ft_transformer":
        return fit_ft_transformer(train_k, test_k, muni_ids, diag_ids)[0], torch_device()
    raise ValueError(f"unknown model: {name}")


def finished_cells(path):
    """(window_months, model) pairs already present in the results CSV."""
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(row["window_months"], row["model"]) for row in csv.DictReader(f)}


def append_result(f, row):
    csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerow(row)
    f.flush()


def train_window(train, k):
    """Last K distinct train periods (`full` = the whole training split)."""
    periods = sorted(train["period"].unique().to_list())
    if k == "full":
        return train, len(periods)
    keep = periods[-k:]
    return train.filter(pl.col("period").is_in(keep)), len(keep)


def run_experiment(windows, models):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    done = finished_cells(RESULTS_CSV)

    panel, diagnoses, municipalities = load_panel()
    panel, muni_ids, diag_ids = add_features(panel, diagnoses, municipalities)
    train, test = time_split(panel)          # same split period as the main run
    y_test = test["count"].to_numpy().astype(float)

    print(f"torch device for TabNet/FT-Transformer: {torch_device()}", flush=True)
    print(f"window order: {[str(w) for w in windows]}, models: {models}", flush=True)

    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        if new_file:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()
            f.flush()

        for window in windows:
            wlabel = str(window)
            train_k, n_periods = train_window(train, window)
            # The profile is re-estimated inside the window, as intended;
            # `test` stays the fresh split - the profile join must not see a
            # diag_month_share column that is already there.
            train_k, test_k = add_seasonal_profile(train_k, test)
            n_train_rows, n_test_rows = train_k.shape[0], test_k.shape[0]
            print(f"\n=== window {wlabel}: {n_periods} periods, "
                  f"{n_train_rows} train / {n_test_rows} test rows ===", flush=True)

            # Needed as the skill reference even when "persistence" is not in
            # --models: lag features are pre-split, so this is the same value
            # in every window.
            persistence_rmsle = rmsle(naive_persistence(test_k), y_test)

            for name in models:
                if (wlabel, name) in done:
                    print(f"  {name}: skipped (already in results.csv)", flush=True)
                    continue
                t0 = time.perf_counter()
                note, value = "", np.nan
                device = torch_device() if name in TORCH_MODELS else "cpu"
                try:
                    pred, device = evaluate(name, train_k, test_k, muni_ids, diag_ids)
                    value = rmsle(pred, y_test)
                    if not np.isfinite(pred).all():
                        note = "predictions contained non-finite values"
                except Exception as e:  # record the failure, keep going
                    note = f"{type(e).__name__}: {e}"
                seconds = time.perf_counter() - t0
                skill = 1.0 - value / persistence_rmsle if np.isfinite(value) else np.nan
                append_result(f, {
                    "window_months": wlabel,
                    "n_train_periods": n_periods,
                    "n_train_rows": n_train_rows,
                    "n_test_rows": n_test_rows,
                    "model": name,
                    "rmsle": value,
                    "skill_vs_persistence": skill,
                    "seconds": f"{seconds:.1f}",
                    "device": device,
                    "note": note,
                })
                status = f"rmsle={value:.4f}" if np.isfinite(value) else f"FAILED ({note})"
                print(f"  {name}: {status}  [{device}, {seconds:.1f}s]", flush=True)


def plot_results(csv_path=RESULTS_CSV, out_path=PLOT_PATH):
    df = pl.read_csv(csv_path).with_columns(pl.col("window_months").cast(pl.String))
    order = [w for w in WINDOW_ORDER if w in df["window_months"].unique().to_list()]
    x = np.arange(len(order))

    colors = {"seasonal": "#64748b", "series_mean": "#0d9488", "xgboost": "#2563eb",
              "embedding_mlp": "#dc2626", "regularized_mlp": "#16a34a",
              "tabnet": "#9333ea", "ft_transformer": "#f59e0b"}
    labels = {"seasonal": "Seasonal naive", "series_mean": "Series mean",
              "xgboost": "XGBoost", "embedding_mlp": "Embedding MLP",
              "regularized_mlp": "Regularized MLP", "tabnet": "TabNet",
              "ft_transformer": "FT-Transformer"}

    fig, ax = plt.subplots(figsize=(9, 5.5))
    persistence = df.filter(pl.col("model") == "persistence")["rmsle"].to_numpy()
    persistence = persistence[np.isfinite(persistence)]
    if len(persistence):
        ax.axhline(persistence[0], color="#111827", linestyle="--", linewidth=1.2,
                   label=f"Persistence ({persistence[0]:.3f})")

    for name in MODEL_ORDER:
        if name == "persistence":
            continue
        sub = df.filter(pl.col("model") == name)
        if sub.is_empty():
            continue
        by_window = {w: r for w, r in
                     zip(sub["window_months"].to_list(), sub["rmsle"].to_list())}
        y = np.array([by_window.get(w, np.nan) for w in order], dtype=float)
        ax.plot(x, y, marker="o", color=colors.get(name), label=labels.get(name, name))

    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_xlabel("training window (months of history)")
    ax.set_ylabel("test RMSLE (lower is better)")
    ax.set_title("NVSC: test RMSLE by training-window length (test set fixed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(out_path).resolve()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NVSC model ranking vs. training-history length (test set fixed)")
    parser.add_argument("--windows", nargs="+", default=WINDOWS,
                        help="training windows to run: any of 12 18 36 72 full")
    parser.add_argument("--models", nargs="+", default=MODEL_ORDER,
                        help=f"models to run: any of {' '.join(MODEL_ORDER)}")
    parser.add_argument("--replot", action="store_true",
                        help=f"rebuild {PLOT_PATH} from {RESULTS_CSV} without training")
    args = parser.parse_args()

    if args.replot:
        plot_results()
        raise SystemExit(0)

    windows = ["full" if str(w).lower() == "full" else int(w) for w in args.windows]
    bad_models = [m for m in args.models if m not in MODEL_ORDER]
    if bad_models:
        print(f"unknown models: {bad_models} (choose from {MODEL_ORDER})", file=sys.stderr)
        raise SystemExit(2)

    run_experiment(windows, args.models)
    plot_results()
