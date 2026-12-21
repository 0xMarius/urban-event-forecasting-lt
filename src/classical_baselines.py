"""
Classical per-series baselines for the monthly count panels: AutoETS, Croston, TSB.
===================================================================================
Answers: do textbook statistical forecasting methods (the M3/M4 comparison class)
beat persistence and the trained models on BPC, KET and NVSC?

Protocol, identical to the trained models: parameters are estimated once, on the
training months only; each test month is then forecast one step ahead from the
actual values up to the month before (rolling origin, no refit). The scored rows
are exactly the test rows of the main pipelines (same split, same lag warm-up),
so RMSLE is directly comparable with results_local/seeds/seed_summary.csv.
The classical models may use the 12 warm-up months the trained models spend on
lag features; those months are history in both cases.

Methods
  AutoETS  statsmodels ETSModel on log1p(count), additive error. Candidates
           ETS(A,N,N), (A,A,N), (A,Ad,N), plus their seasonal (period 12) variants
           when the series has >= 2 full years of training months (BPC never does).
           Chosen per series by AICc on the training months; ETSModel.smooth()
           then runs the fitted parameters through the test months. log1p matches
           the RMSLE metric and the trained models' target. A series that is
           constant over its training months (common on NVSC and BPC leaf; on KET
           part, provisions introduced after the 2022 law change) has no
           parameters to estimate: it gets simple exponential smoothing from that
           constant, updated with each actual test value, at the median alpha
           fitted on the panel's other series. These are counted in n_constant.
  Croston  classic Croston (alpha = 0.1) on raw counts: smoothed non-zero size /
           smoothed interval. The standard baseline for intermittent counts.
  TSB      Teunter-Syntetos-Babai (alpha = beta = 0.1) on raw counts: smoothed
           demand probability x smoothed non-zero size. Unlike Croston it decays
           towards 0 when a series stops.

statsforecast was the first choice but has no Python 3.14 wheel for Windows
(building it needs MSVC), so ETS comes from statsmodels and Croston/TSB are
the short recursions below. AutoARIMA and Theta are not included.

Run from the repository root:
    uv run python src/classical_baselines.py                  # all five panels
    uv run python src/classical_baselines.py --panels ket_article ket_part
    uv run python src/classical_baselines.py --plot-only
Writes results_local/classical_baselines/{results.csv, ets_specs.csv, classical_baselines.png}
and the test predictions to results_local/predictions/ (src/prediction_store.py).
"""

import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from joblib import Parallel, delayed

if __package__:
    from . import bpc_forecast, ket_forecast, nvsc_forecast
    from .count_panel import mae, naive_persistence, rmse, rmsle, time_split
    from .prediction_store import save_predictions
else:  # direct execution: python src/classical_baselines.py
    import bpc_forecast
    import ket_forecast
    import nvsc_forecast
    from count_panel import mae, naive_persistence, rmse, rmsle, time_split
    from prediction_store import save_predictions

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Lithuanian labels on a cp1252 console

OUT_DIR = Path("results_local/classical_baselines")
RESULTS_CSV = OUT_DIR / "results.csv"
SPECS_CSV = OUT_DIR / "ets_specs.csv"
PLOT_PATH = OUT_DIR / "classical_baselines.png"
SEED_SUMMARY = Path("results_local/seeds/seed_summary.csv")

METHODS = ["AutoETS", "Croston", "TSB"]
SEASON = 12
CROSTON_ALPHA = 0.1
TSB_ALPHA, TSB_BETA = 0.1, 0.1
CSV_COLUMNS = ["panel", "method", "rmsle", "mae", "rmse", "skill_vs_persistence", "persistence_rmsle",
               "n_test", "n_series", "n_constant", "n_failed", "seconds"]


# =============================================================================
# Panels: raw series (for the classical models) + the main pipelines' test rows
# =============================================================================

def _bpc(granularity):
    def load():
        g = bpc_forecast.GRANULARITIES[granularity]
        panel, categories, municipalities = bpc_forecast.load_panel(
            label_col=g["label_col"], min_category_total=g["min_total"])
        features = bpc_forecast.add_features(panel, categories, municipalities, label_col=g["label_col"])[0]
        return panel, features, ["savivaldybe", "category"]
    return load


def _ket(granularity):
    def load():
        g = ket_forecast.GRANULARITIES[granularity]
        panel, labels = ket_forecast.load_panel(granularity=granularity, min_total=g["min_total"])
        features = ket_forecast.add_features(panel, labels, granularity=granularity)[0]
        return panel, features, ["label"]
    return load


def _nvsc():
    panel, diagnoses, municipalities = nvsc_forecast.load_panel()
    features = nvsc_forecast.add_features(panel, diagnoses, municipalities)[0]
    return panel, features, ["savivaldybe", "diagnosis"]


PANELS = {  # name -> (loader, (dataset, group) in seed_summary.csv)
    "bpc_category": (_bpc("category"), ("bpc", "category")),
    "bpc_leaf": (_bpc("leaf"), ("bpc", "leaf")),
    "ket_article": (_ket("article"), ("ket", "article")),
    "ket_part": (_ket("part"), ("ket", "part")),
    "nvsc": (_nvsc, ("nvsc", "diagnosis-count")),
}


# =============================================================================
# Methods. Each takes one series (sorted by period) and the number of training
# rows, and returns one-step-ahead predictions for rows n_train.. (count scale).
# =============================================================================

def croston(x):
    """One-step-ahead Croston forecasts for every position of x (f[t] uses x[:t])."""
    f = np.zeros(len(x))
    z = p = None
    q = 1  # periods since the last non-zero value, counting the current one
    for t, v in enumerate(x):
        f[t] = z / p if z is not None else 0.0
        if v > 0:
            if z is None:
                z, p = float(v), float(q)
            else:
                z += CROSTON_ALPHA * (v - z)
                p += CROSTON_ALPHA * (q - p)
            q = 1
        else:
            q += 1
    return f


def tsb(x):
    """One-step-ahead TSB forecasts for every position of x (f[t] uses x[:t])."""
    f = np.zeros(len(x))
    z = prob = None
    for t, v in enumerate(x):
        f[t] = prob * z if z is not None else 0.0
        if z is None:
            if v > 0:  # initialise at the first non-zero value
                z, prob = float(v), 1.0 / (t + 1)
            continue
        prob += TSB_BETA * ((v > 0) - prob)
        if v > 0:
            z += TSB_ALPHA * (v - z)
    return f


def ets_candidates(n_train):
    specs = [("N", False, False), ("A", False, False), ("A", True, False)]
    if n_train >= 2 * SEASON + 2:
        specs += [(t, d, True) for t, d, _ in specs]
    return specs


def _ets_model(y, spec):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    trend, damped, seasonal = spec
    return ETSModel(y, error="add", trend="add" if trend == "A" else None, damped_trend=damped,
                    seasonal="add" if seasonal else None, seasonal_periods=SEASON if seasonal else None)


def spec_name(spec):
    trend, damped, seasonal = spec
    return f"ETS(A,{trend}{'d' if damped else ''},{'A' if seasonal else 'N'})"


def ses_from(x, n_train, alpha):
    """Simple exponential smoothing on log1p, started at the last training value and
    updated with each actual test value: one-step predictions for rows n_train.."""
    y = np.log1p(np.asarray(x, dtype=float))
    level, out = y[n_train - 1], []
    for v in y[n_train:]:
        out.append(level)
        level += alpha * (v - level)
    return np.clip(np.expm1(np.array(out)), 0, None)


def auto_ets(x, n_train):
    """Returns (predictions for rows n_train.., status, alpha). Status is the chosen
    spec, 'constant' or 'failed: ...' (then the prediction falls back to persistence).
    A constant training series has no alpha to estimate: it returns predictions None,
    and run_panel fills them with ses_from() at the panel's median fitted alpha."""
    y = np.log1p(np.asarray(x, dtype=float))
    y_train = y[:n_train]
    if n_train < 4 or np.ptp(y_train) == 0:
        return None, "constant", np.nan
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for spec in ets_candidates(n_train):
            try:
                res = _ets_model(y_train, spec).fit(disp=False)
            except Exception:  # a candidate that cannot be fitted is skipped
                continue
            score = res.aicc if np.isfinite(res.aicc) else res.aic
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, spec, res.params, res.model.param_names)
        persistence = np.asarray(x[n_train - 1:-1], dtype=float)
        if best is None:
            return persistence, "failed: no candidate fitted", np.nan
        _, spec, params, names = best
        alpha = float(np.asarray(params)[list(names).index("smoothing_level")])
        try:
            log_pred = np.asarray(_ets_model(y, spec).smooth(params).fittedvalues)[n_train:]
        except Exception as e:
            return persistence, f"failed: {type(e).__name__}", np.nan
    pred = np.expm1(log_pred)
    if not np.isfinite(pred).all():
        return persistence, "failed: non-finite", np.nan
    return np.clip(pred, 0, None), spec_name(spec), alpha


# =============================================================================
# Runner
# =============================================================================

def series_arrays(panel, keys, split_period):
    """[(key tuple, counts sorted by period, n_train, test periods)] per series."""
    out = []
    agg = panel.drop_nulls("count").sort(keys + ["period"]).group_by(keys, maintain_order=True).agg(
        pl.col("count"), pl.col("period"))
    for row in agg.iter_rows(named=True):
        counts = np.asarray(row["count"], dtype=float)
        periods = np.asarray(row["period"])
        n_train = int((periods < split_period).sum())
        if n_train == 0 or n_train == len(periods):
            continue
        out.append((tuple(row[k] for k in keys), counts, n_train, periods[n_train:]))
    return out


def predictions_frame(series, preds, keys):
    rows = {k: [] for k in keys}
    rows["period"], rows["pred"] = [], []
    for (key, _, _, test_periods), p in zip(series, preds):
        for i, k in enumerate(keys):
            rows[k].extend([key[i]] * len(test_periods))
        rows["period"].extend(test_periods.tolist())
        rows["pred"].extend(np.asarray(p, dtype=float).tolist())
    return pl.DataFrame(rows)


def score_against_test(test, pred_frame, keys):
    joined = test.select(keys + ["period", "count", "lag1"]).join(
        pred_frame, on=keys + ["period"], how="left", maintain_order="left")
    missing = joined["pred"].null_count()
    if missing:
        raise RuntimeError(f"{missing} test rows have no classical prediction")
    return joined["pred"].to_numpy(), joined["count"].to_numpy().astype(float)


def run_panel(name, methods, n_jobs):
    loader, _ = PANELS[name]
    print(f"\n=== {name} ===", flush=True)
    panel, features, keys = loader()
    train, test = time_split(features)
    split_period = test["period"].min()
    series = series_arrays(panel, keys, split_period)
    y_true = test["count"].to_numpy().astype(float)
    persistence_rmsle = rmsle(naive_persistence(test), y_true)
    print(f"{len(series)} series, {len(test)} test rows, persistence RMSLE {persistence_rmsle:.4f}", flush=True)

    rows, spec_counts = [], {}
    for method in methods:
        t0 = time.perf_counter()
        n_constant = n_failed = 0
        if method == "AutoETS":
            results = Parallel(n_jobs=n_jobs, batch_size=16)(
                delayed(auto_ets)(counts, n_train) for _, counts, n_train, _ in series)
            alphas = np.array([a for _, _, a in results], dtype=float)
            pooled_alpha = float(np.nanmedian(alphas)) if np.isfinite(alphas).any() else 0.5
            preds = [p if p is not None else ses_from(counts, n_train, pooled_alpha)
                     for (p, _, _), (_, counts, n_train, _) in zip(results, series)]
            for _, status, _ in results:
                status = "failed" if status.startswith("failed") else status
                spec_counts[status] = spec_counts.get(status, 0) + 1
            spec_counts[f"pooled alpha for constant series = {pooled_alpha:.3f}"] = 0
            n_constant = sum(s == "constant" for _, s, _ in results)
            n_failed = sum(s.startswith("failed") for _, s, _ in results)
        else:
            fn = croston if method == "Croston" else tsb
            preds = [fn(counts)[n_train:] for _, counts, n_train, _ in series]
        pred, y = score_against_test(test, predictions_frame(series, preds, keys), keys)
        value = rmsle(pred, y)
        seconds = time.perf_counter() - t0
        save_predictions(name, method, test, pred, keys)
        rows.append({"panel": name, "method": method, "rmsle": value, "mae": mae(pred, y), "rmse": rmse(pred, y),
                     "skill_vs_persistence": 1.0 - value / persistence_rmsle,
                     "persistence_rmsle": persistence_rmsle, "n_test": len(y), "n_series": len(series),
                     "n_constant": n_constant, "n_failed": n_failed, "seconds": f"{seconds:.1f}"})
        print(f"  {method:<8} rmsle={value:.4f} skill={1 - value / persistence_rmsle:+.3f} "
              f"constant={n_constant} failed={n_failed} [{seconds:.1f}s]", flush=True)
    return rows, spec_counts


def run(panels, methods, n_jobs):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            done = {(r["panel"], r["method"]) for r in csv.DictReader(f)}
    new_file = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f, \
            open(SPECS_CSV, "a", newline="", encoding="utf-8") as fs:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        spec_writer = csv.writer(fs)
        if new_file:
            writer.writeheader()
        if fs.tell() == 0:
            spec_writer.writerow(["panel", "status", "n_series"])
        for name in panels:
            todo = [m for m in methods if (name, m) not in done]
            if not todo:
                print(f"{name}: all methods already in {RESULTS_CSV}")
                continue
            rows, spec_counts = run_panel(name, todo, n_jobs)
            for row in rows:
                writer.writerow(row)
            for status, n in sorted(spec_counts.items(), key=lambda kv: -kv[1]):
                spec_writer.writerow([name, status, n])
            f.flush()
            fs.flush()


# =============================================================================
# Summary chart: naive baselines, classical methods, best trained model
# =============================================================================

NAIVE = {"persistence", "series-mean", "seasonal"}
KIND_COLORS = {"naive": "#9ca3af", "classical": "#0d9488", "trained": "#2563eb"}


def plot():
    res = pl.read_csv(RESULTS_CSV)
    ref = pl.read_csv(SEED_SUMMARY) if SEED_SUMMARY.exists() else None
    panels = [p for p in PANELS if p in res["panel"].unique().to_list()]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.1 * len(panels) + 0.6), squeeze=False)
    for ax, name in zip(axes[:, 0], panels):
        bars = []  # (label, value, std, kind)
        if ref is not None:
            dataset, group = PANELS[name][1]
            r = ref.filter((pl.col("dataset") == dataset) & (pl.col("group") == group))
            for row in r.filter(pl.col("method").is_in(list(NAIVE))).iter_rows(named=True):
                bars.append((row["method"], row["mean"], 0.0, "naive"))
            trained = r.filter(~pl.col("method").is_in(list(NAIVE))).sort("mean")
            if trained.height:
                best = trained.row(0, named=True)
                bars.append((f"{best['method']} (best trained)", best["mean"], best["std"], "trained"))
        for row in res.filter(pl.col("panel") == name).iter_rows(named=True):
            bars.append((row["method"], row["rmsle"], 0.0, "classical"))
        bars.sort(key=lambda b: b[1])
        y = np.arange(len(bars))
        ax.barh(y, [b[1] for b in bars], height=0.7, color=[KIND_COLORS[b[3]] for b in bars])
        for yi, b in zip(y, bars):
            if b[2] > 0:  # seed spread exists only for the trained model
                ax.errorbar(b[1], yi, xerr=b[2], color="#374151", capsize=2, linewidth=1)
        for yi, b in zip(y, bars):
            ax.text(b[1] + b[2] + 0.005, yi, f"{b[1]:.3f}", va="center", fontsize=8, color="#111827")
        ax.set_yticks(y, [b[0] for b in bars], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(name.replace("_", " "), fontsize=10, loc="left")
        ax.set_xlim(0, max(b[1] + b[2] for b in bars) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel("test RMSLE (lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in KIND_COLORS.values()]
    fig.legend(handles, ["naive baseline", "classical (this script)", "best trained model, mean of 5 seeds"],
               loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"wrote {PLOT_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--panels", nargs="+", choices=list(PANELS), default=list(PANELS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="parallel workers for AutoETS")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(args.panels, args.methods, args.jobs)
    if not RESULTS_CSV.exists():
        sys.exit(f"{RESULTS_CSV} not found: run without --plot-only first")
    print(pl.read_csv(RESULTS_CSV))
    plot()


if __name__ == "__main__":
    main()
