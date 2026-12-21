"""
Throwaway diagnostic: why does NVSC TabNet produce ~1e13 predicted counts?
==============================================================================
Rebuilds the NVSC panel exactly like main.py run_nvsc / src/nvsc_forecast.py
__main__ (load_panel -> add_features -> time_split -> add_seasonal_profile),
replicates fit_tabnet()'s body but keeps the RAW log-space predictions (before
expm1/clip) for both test and train rows, and dumps everything needed to decide
whether the blow-up is feature extrapolation or training instability.

Outputs: cache/nvsc_tabnet_diag.npz (+ cache/nvsc_tabnet_diag_seed7.npz for the
seed-sensitivity check). Prints the full diagnostic report to stdout.

Run from repo root:  uv run python scripts/diag_nvsc_tabnet.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.nvsc_forecast import (  # noqa: E402
    DIAG_EMBED_DIM,
    FEATURE_COLS,
    MUNI_EMBED_DIM,
    add_features,
    add_seasonal_profile,
    load_panel,
    time_split,
)
from src.tabnet_model import train_tabnet, train_val_split  # noqa: E402

OUT_DIR = Path("cache")
OUT_DIR.mkdir(exist_ok=True)
OUT_NPZ = OUT_DIR / "nvsc_tabnet_diag.npz"
OUT_NPZ_SEED7 = OUT_DIR / "nvsc_tabnet_diag_seed7.npz"

META_COLS = ["period", "muni_id", "diag_id", "month", "count"]
DIAG_FEATURE_COLS = ["lag1", "lag2", "lag12", "rate3", "total_lag1", "diag_month_share"]
# all feature cols in x_* order: standardized continuous first, then raw cat ids
X_COLS = FEATURE_COLS + ["muni_id", "diag_id"]


def build_xy(train, test):
    """Exact replica of nvsc_forecast.fit_tabnet's feature assembly."""
    cont_cols = FEATURE_COLS
    mu = train.select(cont_cols).to_numpy().mean(axis=0)
    sigma = train.select(cont_cols).to_numpy().std(axis=0)
    sigma[sigma == 0] = 1.0

    x_train_cont = (train.select(cont_cols).to_numpy() - mu) / sigma
    x_test_cont = (test.select(cont_cols).to_numpy() - mu) / sigma
    m_train = train["muni_id"].to_numpy().reshape(-1, 1)
    d_train = train["diag_id"].to_numpy().reshape(-1, 1)
    m_test = test["muni_id"].to_numpy().reshape(-1, 1)
    d_test = test["diag_id"].to_numpy().reshape(-1, 1)

    x_train = np.concatenate([x_train_cont, m_train, d_train], axis=1).astype(np.float32)
    x_test = np.concatenate([x_test_cont, m_test, d_test], axis=1).astype(np.float32)
    y_train = np.log1p(train["count"].to_numpy().astype(float))
    return x_train, x_test, y_train, mu, sigma


def fit(train, test, muni_ids, diag_ids, seed):
    x_train, x_test, y_train, mu, sigma = build_xy(train, test)
    t0 = time.time()
    raw_test, model = train_tabnet(
        x_train, y_train, x_test,
        cat_idxs=[len(FEATURE_COLS), len(FEATURE_COLS) + 1],
        cat_dims=[len(muni_ids), len(diag_ids)],
        cat_emb_dim=[MUNI_EMBED_DIM, DIAG_EMBED_DIM],
        task="regression",
        seed=seed,
        train_times=train["period"].to_numpy(),
    )
    print(f"[seed={seed}] fit took {time.time() - t0:.0f}s", flush=True)
    return raw_test, model, x_train, x_test, mu, sigma


def quantiles(name, arr):
    q = np.percentile(arr, [0, 50, 99, 99.9, 100])
    print(f"  {name:<34} min={q[0]:10.3f} p50={q[1]:8.3f} p99={q[2]:9.3f} "
          f"p99.9={q[3]:9.3f} max={q[4]:10.3f}", flush=True)
    return q


def main():
    panel, diagnoses, municipalities = load_panel()
    panel, muni_ids, diag_ids = add_features(panel, diagnoses, municipalities)
    train, test = time_split(panel)
    train, test = add_seasonal_profile(train, test)

    raw_test, model, x_train, x_test, mu, sigma = fit(train, test, muni_ids, diag_ids, seed=42)

    print("Predicting on train rows (raw log-space)...", flush=True)
    raw_train = model.predict(x_train).ravel().astype(np.float64)
    raw_test = raw_test.astype(np.float64)

    fit_idx, val_idx = train_val_split(train["period"].to_numpy())
    val_mask = np.zeros(len(train), dtype=bool)
    val_mask[val_idx] = True

    hist = dict(model.history.history)
    best_epoch = int(getattr(model, "best_epoch", -1))
    best_cost = float(getattr(model, "best_cost", np.nan))
    n_epochs = len(hist.get("loss", []))

    # ---- save --------------------------------------------------------------
    save_kwargs = dict(
        raw_log_test=raw_test,
        raw_log_train=raw_train,
        train_is_val=val_mask,
        hist_loss=np.asarray(hist.get("loss", [])),
        hist_lr=np.asarray(hist.get("lr", [])),
        hist_validation_rmse=np.asarray(hist.get("validation_rmse", [])),
        best_epoch=np.int64(best_epoch),
        best_cost=np.float64(best_cost),
        n_epochs=np.int64(n_epochs),
        cont_mu=mu,
        cont_sigma=sigma,
        feature_cols=np.array(FEATURE_COLS),
        x_cols=np.array(X_COLS),
    )
    for prefix, frame in (("test", test), ("train", train)):
        for c in META_COLS + DIAG_FEATURE_COLS:
            save_kwargs[f"{prefix}_{c}"] = frame[c].to_numpy()
        save_kwargs[f"{prefix}_savivaldybe"] = frame["savivaldybe"].to_numpy()
        save_kwargs[f"{prefix}_diagnosis"] = frame["diagnosis"].to_numpy()
    np.savez(OUT_NPZ, **save_kwargs)
    print(f"saved {OUT_NPZ.resolve()}", flush=True)

    # ---- report ------------------------------------------------------------
    y_train = train["count"].to_numpy().astype(float)
    log_max_train = np.log1p(y_train.max())
    print("\n=== log-space prediction quantiles (seed=42) ===", flush=True)
    print(f"  log1p(max train count) = {log_max_train:.3f} (max train count = {y_train.max():.0f})")
    quantiles("train (all fit+val rows)", raw_train)
    quantiles("train fit rows only", raw_train[~val_mask])
    quantiles("validation tail rows", raw_train[val_mask])
    quantiles("test", raw_test)

    threshold = log_max_train + 1.0
    n_over = int((raw_test > threshold).sum())
    print(f"\ntest rows with log pred > log1p(max train count)+1 = {threshold:.3f}: "
          f"{n_over} / {len(raw_test)}", flush=True)

    # concentration of extremes
    over_mask = raw_test > threshold
    if n_over:
        over = test.filter(pl.Series("over", over_mask)).with_columns(
            pl.Series("raw_log_pred", raw_test[over_mask])
        )
        print("\nextremes by diagnosis (top 10):")
        print(over.group_by("diagnosis").agg(
            pl.len().alias("n"), pl.col("raw_log_pred").max().alias("max_logpred")
        ).sort("n", descending=True).head(10))
        print("extremes by municipality (top 10):")
        print(over.group_by("savivaldybe").agg(
            pl.len().alias("n"), pl.col("raw_log_pred").max().alias("max_logpred")
        ).sort("n", descending=True).head(10))
        print("extremes by period (top 10):")
        print(over.group_by("period").agg(
            pl.len().alias("n"), pl.col("raw_log_pred").max().alias("max_logpred")
        ).sort("n", descending=True).head(10))

    # top-20 offending rows, raw features + z-scores vs train
    print("\n=== top 20 test rows by raw log pred ===", flush=True)
    train_min = {c: float(train[c].min()) for c in FEATURE_COLS}
    train_max = {c: float(train[c].max()) for c in FEATURE_COLS}
    order = np.argsort(-raw_test)[:20]
    test_np = test.select(META_COLS + DIAG_FEATURE_COLS + ["savivaldybe", "diagnosis"])
    print(f"{'diagnosis':<32} {'municipality':<24} {'period':>6} {'actual':>7} {'logpred':>8}")
    for i in order:
        row = test_np.row(i)
        rec = dict(zip(META_COLS + DIAG_FEATURE_COLS + ["savivaldybe", "diagnosis"], row))
        print(f"{rec['diagnosis'][:31]:<32} {rec['savivaldybe'][:23]:<24} "
              f"{rec['period']:>6} {rec['count']:>7.0f} {raw_test[i]:>8.2f}")
        for j, c in enumerate(FEATURE_COLS):
            z = x_test[i, j]  # standardized cols: x_test value IS the z-score
            print(f"      {c:<18} raw={rec[c]:>14.3f} z={z:>9.2f}  "
                  f"train[min,max]=[{train_min[c]:.3f}, {train_max[c]:.3f}]")
        print(f"      muni_id={test['muni_id'][i]} diag_id={test['diag_id'][i]}")

    # ---- training history ---------------------------------------------------
    print("\n=== training history (seed=42) ===", flush=True)
    print(f"best_epoch={best_epoch} of {n_epochs} epochs trained "
          f"(max_epochs=300, patience=30); best validation_rmse={best_cost:.5f}")
    vr = np.asarray(hist.get("validation_rmse", []))
    if len(vr):
        print("validation_rmse: first5="
              + ", ".join(f"{v:.4f}" for v in vr[:5])
              + "  last5=" + ", ".join(f"{v:.4f}" for v in vr[-5:]))
        print(f"validation_rmse min={vr.min():.4f} at epoch {int(np.argmin(vr))}, "
              f"median={np.median(vr):.4f}, max={vr.max():.4f}")
        # stability: was the tail of training flat or drifting?
        tail = vr[max(0, len(vr) - 30):]
        print(f"last-30-epoch validation_rmse range: [{tail.min():.4f}, {tail.max():.4f}]")
    tl = np.asarray(hist.get("loss", []))
    if len(tl):
        print("train loss: first5=" + ", ".join(f"{v:.4f}" for v in tl[:5])
              + "  last5=" + ", ".join(f"{v:.4f}" for v in tl[-5:]))

    # ---- seed sensitivity ---------------------------------------------------
    print("\n=== seed sensitivity: refit with seed=7 ===", flush=True)
    raw_test7, model7, _, _, _, _ = fit(train, test, muni_ids, diag_ids, seed=7)
    raw_test7 = raw_test7.astype(np.float64)
    quantiles("test (seed=7)", raw_test7)
    n_over7 = int((raw_test7 > threshold).sum())
    print(f"seed=7: max log pred={raw_test7.max():.3f}, rows over threshold={n_over7}")
    np.savez(OUT_NPZ_SEED7, raw_log_test=raw_test7,
             hist_validation_rmse=np.asarray(dict(model7.history.history).get("validation_rmse", [])),
             best_epoch=np.int64(int(getattr(model7, "best_epoch", -1))))
    print(f"saved {OUT_NPZ_SEED7.resolve()}", flush=True)


if __name__ == "__main__":
    main()
