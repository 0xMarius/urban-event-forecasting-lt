"""
Throwaway check: does the LOG_FEATURE_COLS log1p fix remove the ~1e13 NVSC
TabNet predictions? Runs the real panel through the new fit_tabnet and prints
max predicted count, its log1p equivalent, RMSLE vs actuals, and best epoch.

Run from repo root:  uv run python scripts/nvsc_tabnet_check.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from src.nvsc_forecast import (  # noqa: E402
    add_features,
    add_seasonal_profile,
    fit_tabnet,
    load_panel,
    rmsle,
    time_split,
)


def main():
    panel, diagnoses, municipalities = load_panel()
    panel, muni_ids, diag_ids = add_features(panel, diagnoses, municipalities)
    train, test = time_split(panel)
    train, test = add_seasonal_profile(train, test)

    y_test = test["count"].to_numpy().astype(float)
    pred, model = fit_tabnet(train, test, muni_ids, diag_ids)

    print(f"predicted counts: min={pred.min():.3f} p50={np.percentile(pred, 50):.3f} "
          f"p99={np.percentile(pred, 99):.2f} p99.9={np.percentile(pred, 99.9):.2f} "
          f"max={pred.max():.2f}")
    print(f"log1p(max pred) = {np.log1p(pred.max()):.3f}  "
          f"(log1p(max train count) = {np.log1p(train['count'].max()):.3f})")
    print(f"best_epoch={model.best_epoch}  best validation_rmse={model.best_cost:.5f}")
    print(f"RMSLE vs test counts = {rmsle(pred, y_test):.4f}  (previous TabNet 0.4349, XGBoost 0.3251)")


if __name__ == "__main__":
    main()
