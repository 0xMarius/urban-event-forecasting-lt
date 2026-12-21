"""
TabNet hyperparameter search across the six main.py comparisons.
==============================================================================
For each comparison (bpc category, bpc leaf, ket article, ket part, notam,
nvsc) the SAME train/test data is built exactly as main.py's run_* functions
do, then each config in GRID is fit through that dataset's fit_tabnet adapter
(params=...) with max_epochs=100 (early stopping still applies via patience).
The ONLY score recorded is model.best_cost - the validation metric at the
best epoch (rmse for regression panels, auc/accuracy for NOTAM); held-out
test predictions are never scored here. Regression configs minimize
best_cost, NOTAM maximizes it.

Results are appended incrementally to cache/tabnet_tuning.json, keyed by
comparison + config, so a rerun skips configs that already finished. Each
comparison's entries also carry a fingerprint (hash of the dataset module,
src/tabnet_model.py and SEARCH_MAX_EPOCHS); if that changes, the stale entries
are discarded and every config is refit. The winner is picked only among the
configs currently in GRID.

    uv run python tune_tabnet.py                 # all six comparisons
    uv run python tune_tabnet.py --only nvsc     # just one

Run with OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 on CPU.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.bpc_forecast import (  # noqa: E402
    GRANULARITIES as BPC_GRANULARITIES,
    add_features as bpc_add_features,
    fit_tabnet as bpc_fit_tabnet,
    load_panel as bpc_load_panel,
    time_split as bpc_time_split,
)
from src.ket_forecast import (  # noqa: E402
    GRANULARITIES as KET_GRANULARITIES,
    add_features as ket_add_features,
    fit_tabnet as ket_fit_tabnet,
    load_panel as ket_load_panel,
    time_split as ket_time_split,
)
from src.notam_forecast import (  # noqa: E402
    add_features as notam_add_features,
    fit_tabnet as notam_fit_tabnet,
    load_panel as notam_load_panel,
    time_split as notam_time_split,
)
from src.nvsc_forecast import (  # noqa: E402
    add_features as nvsc_add_features,
    add_seasonal_profile as nvsc_add_seasonal_profile,
    fit_tabnet as nvsc_fit_tabnet,
    load_panel as nvsc_load_panel,
    time_split as nvsc_time_split,
)

RESULTS_PATH = Path("cache/tabnet_tuning.json")
SEARCH_MAX_EPOCHS = 100

GRID = [
    {},
    {"n_d": 16, "n_a": 16, "n_steps": 3},
    {"n_d": 32, "n_a": 32, "n_steps": 3, "gamma": 1.3},
    {"n_steps": 5},
    {"lr": 0.01},
    {"lr": 0.005, "lambda_sparse": 0.001},
    {"n_d": 8, "n_a": 8, "n_steps": 3, "gamma": 1.0},
    {"lr": 0.005, "n_d": 16, "n_a": 16},
]


def _build_bpc(granularity):
    """Same data as main.py run_bpc -> (fit_fn) calling bpc fit_tabnet."""
    label_col = BPC_GRANULARITIES[granularity]["label_col"]
    min_total = BPC_GRANULARITIES[granularity]["min_total"]
    panel, categories, municipalities = bpc_load_panel(label_col=label_col, min_category_total=min_total)
    panel, muni_ids, cat_ids = bpc_add_features(panel, categories, municipalities, label_col=label_col)
    train, test = bpc_time_split(panel)
    return lambda params: bpc_fit_tabnet(train, test, muni_ids, cat_ids,
                                         params=params, granularity=granularity)[1]


def _build_ket(granularity):
    min_total = KET_GRANULARITIES[granularity]["min_total"]
    panel, labels = ket_load_panel(granularity=granularity, min_total=min_total)
    panel, label_ids = ket_add_features(panel, labels, granularity=granularity)
    train, test = ket_time_split(panel)
    return lambda params: ket_fit_tabnet(train, test, label_ids,
                                         params=params, granularity=granularity)[1]


def _build_notam():
    panel = notam_load_panel()
    panel, zone_ids = notam_add_features(panel)
    train, test = notam_time_split(panel)
    return lambda params: notam_fit_tabnet(train, test, zone_ids, params=params)[1]


def _build_nvsc():
    panel, diagnoses, municipalities = nvsc_load_panel()
    panel, muni_ids, diag_ids = nvsc_add_features(panel, diagnoses, municipalities)
    train, test = nvsc_time_split(panel)
    train, test = nvsc_add_seasonal_profile(train, test)
    return lambda params: nvsc_fit_tabnet(train, test, muni_ids, diag_ids, params=params)[1]


# name -> (data builder, maximize?, dataset module) - maximize=True means
# higher best_cost is better (NOTAM's validation auc, or accuracy when the
# validation period is single-class); the regression panels minimize
# validation rmse. The module path feeds the cache fingerprint.
COMPARISONS = {
    "bpc-category": (lambda: _build_bpc("category"), False, "src/bpc_forecast.py"),
    "bpc-leaf": (lambda: _build_bpc("leaf"), False, "src/bpc_forecast.py"),
    "ket-article": (lambda: _build_ket("article"), False, "src/ket_forecast.py"),
    "ket-part": (lambda: _build_ket("part"), False, "src/ket_forecast.py"),
    "notam": (_build_notam, True, "src/notam_forecast.py"),
    "nvsc": (_build_nvsc, False, "src/nvsc_forecast.py"),
}

ROOT = Path(__file__).resolve().parent


def _fingerprint(module_path):
    """Hash of everything that can change a config's validation score."""
    h = hashlib.sha256()
    for rel in (module_path, "src/tabnet_model.py"):
        h.update((ROOT / rel).read_bytes())
    h.update(f"max_epochs={SEARCH_MAX_EPOCHS}".encode())
    return h.hexdigest()[:16]


def _config_key(params):
    return json.dumps(params, sort_keys=True) if params else "default"


def _load_results():
    if RESULTS_PATH.is_file():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {}


def _save_results(results):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")


def run_comparison(name, fit_fn, maximize, results, fingerprint):
    entry = results.get(name)
    if not isinstance(entry, dict) or entry.get("fingerprint") != fingerprint:
        if entry:
            print(f"[{name}] cached results are from a different pipeline version "
                  f"- discarding and refitting all configs", flush=True)
        entry = results[name] = {"fingerprint": fingerprint, "configs": {}}
    done = entry["configs"]
    for i, params in enumerate(GRID):
        key = _config_key(params)
        if key in done:
            print(f"[{name}] config {i} {key}: already done "
                  f"(best_cost={done[key]['best_cost']})", flush=True)
            continue
        fit_params = dict(params)
        fit_params["max_epochs"] = SEARCH_MAX_EPOCHS
        print(f"[{name}] config {i}/{len(GRID) - 1} {key} ...", flush=True)
        t0 = time.time()
        model = fit_fn(fit_params)
        best_cost = float(getattr(model, "best_cost", float("nan")))
        done[key] = {
            "params": params,
            "best_cost": best_cost,
            "best_epoch": int(getattr(model, "best_epoch", -1)),
            "seconds": round(time.time() - t0, 1),
        }
        _save_results(results)
        print(f"[{name}] config {i} {key}: best_cost={best_cost:.5f} "
              f"(best_epoch={done[key]['best_epoch']}, {done[key]['seconds']}s)", flush=True)
    grid_keys = {_config_key(p) for p in GRID}
    scored = [(v["best_cost"], k) for k, v in done.items() if k in grid_keys]
    best = max(scored) if maximize else min(scored)
    direction = "max" if maximize else "min"
    print(f"[{name}] done. best ({direction}) best_cost={best[0]:.5f} <- {best[1]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(COMPARISONS),
                        help="run just one comparison instead of all six")
    args = parser.parse_args()

    names = [args.only] if args.only else list(COMPARISONS)
    results = _load_results()
    for name in names:
        builder, maximize, module_path = COMPARISONS[name]
        print(f"\n=== {name} (validation {'auc/accuracy, higher is better' if maximize else 'rmse, lower is better'}) ===",
              flush=True)
        fit_fn = builder()
        run_comparison(name, fit_fn, maximize, results, _fingerprint(module_path))


if __name__ == "__main__":
    main()
