"""
Multi-horizon experiment: how does each method's accuracy change as the
forecast is made further ahead?
==============================================================================
Direct multi-horizon forecasting: for horizon h, every model is trained on
features known h periods before the target (see each pipeline's
add_features(horizon=...)); the test target periods are the same at every
horizon (the horizon=1 split boundary is reused). horizon=1 reproduces the
main main.py comparison exactly.

Horizons: BPC 1-3 months (20-month panel, 3 test months), KET and NVSC 1, 3, 6
and 12 months, NOTAM 1, 3 and 7 days. Each (dataset, horizon) result is saved
to results_local/horizon/<dataset>_h<h>.json as soon as it finishes, so an
interrupted run resumes where it stopped (delete a file to recompute it).

    uv run python horizon_experiment.py                       # everything
    uv run python horizon_experiment.py --only nvsc           # one dataset
    uv run python horizon_experiment.py --fast                # skip TabNet, FT-Transformer, TabM, MLP-PLR and all TabPFNs
    uv run python horizon_experiment.py --plot-only           # redraw from saved results
    uv run python horizon_experiment.py --seeds 5             # horizon-1 seed-stability check
    uv run python horizon_experiment.py --seeds 5 --only nvsc --models XGBoost TabNet FT-Transformer

--seeds N reruns the horizon-1 comparison with seed offsets 0..N-1 (src/seeding.py;
offset 0 is the default seed, so the saved horizon-1 result is reused for it) and
writes per-seed results to results_local/seeds/ plus a mean/std summary table.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from main import (
    BPC_GRANULARITIES,
    KET_GRANULARITIES,
    METHOD_COLORS,
    MODEL_NAMES,
    make_barchart,
    run_bpc,
    run_ket,
    run_notam,
    run_nvsc,
    save_and_open,
)
from src.model_availability import select_models
from src.seeding import set_seed_offset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = Path("results_local/horizon")
SEED_DIR = Path("results_local/seeds")
SLOW_MODELS = {"TabNet", "FT-Transformer", "TabM", "MLP-PLR", "TabPFN", "TabPFN-3.5", "TabPFN-4"}

# key -> (horizons, run(horizon, models) -> {group: {method: score}}, unit, metric label,
#         higher_is_better, persistence key)
DATASETS = {
    "bpc": ([1, 2, 3],
            lambda h, m: {g: run_bpc(g, horizon=h, models=m) for g in BPC_GRANULARITIES},
            "months", "RMSLE", False, "persistence"),
    "ket": ([1, 3, 6, 12],
            lambda h, m: {g: run_ket(g, horizon=h, models=m) for g in KET_GRANULARITIES},
            "months", "RMSLE", False, "persistence"),
    "nvsc": ([1, 3, 6, 12],
             lambda h, m: {"diagnosis-count": run_nvsc(horizon=h, models=m)},
             "months", "RMSLE", False, "persistence"),
    "notam": ([1, 3, 7],
              lambda h, m: {"zone-activation": run_notam(horizon=h, models=m)},
              "days", "ROC AUC", True, "yesterday-persistence"),
}
BASELINES = {"persistence", "series-mean", "seasonal", "always-inactive", "yesterday-persistence", "zone-rate"}


def result_path(key, horizon):
    return OUT_DIR / f"{key}_h{horizon}.json"


def run_dataset(key, horizons, run, models):
    for h in horizons:
        print(f"[{key} h={h}]", flush=True)
        _merge_missing(result_path(key, h), run, models, horizon=h)


def load_results(key, horizons):
    """{group: {method: {horizon: score}}} from whatever result files exist."""
    table = {}
    for h in horizons:
        path = result_path(key, h)
        if not path.is_file():
            continue
        for group, scores in json.loads(path.read_text(encoding="utf-8")).items():
            for method, score in scores.items():
                table.setdefault(group, {}).setdefault(method, {})[h] = score
    return table


def skill(score, persistence, higher_is_better):
    """Positive = better than persistence at the same horizon. RMSLE: 1 - model/persistence;
    AUC: relative gain over persistence's AUC."""
    if higher_is_better:
        return score / persistence - 1.0
    return 1.0 - score / persistence


def plot_dataset(key, horizons, unit, metric, higher_is_better, persistence_key):
    table = load_results(key, horizons)
    if not table:
        return None
    groups = list(table)
    fig, axes = plt.subplots(2, len(groups), figsize=(6.5 * len(groups), 8), squeeze=False)
    rows = []
    for col, group in enumerate(groups):
        methods = table[group]
        ax_metric, ax_skill = axes[0][col], axes[1][col]
        persistence = methods.get(persistence_key, {})
        for method, by_h in methods.items():
            hs = sorted(by_h)
            is_baseline = method in BASELINES
            style = dict(color=METHOD_COLORS.get(method, "#9ca3af"), marker="o",
                         linestyle="--" if is_baseline else "-", linewidth=1.5 if is_baseline else 2,
                         label=method)
            ax_metric.plot(hs, [by_h[h] for h in hs], **style)
            sk_hs = [h for h in hs if h in persistence]
            if method != persistence_key:
                ax_skill.plot(sk_hs, [100 * skill(by_h[h], persistence[h], higher_is_better) for h in sk_hs],
                              **style)
            for h in hs:
                rows.append({"dataset": key, "group": group, "method": method, "horizon": h,
                             metric: round(by_h[h], 4),
                             "skill_vs_persistence_%": (round(100 * skill(by_h[h], persistence[h], higher_is_better), 1)
                                                        if h in persistence else "")})
        for ax in (ax_metric, ax_skill):
            ax.set_xticks(horizons)
            ax.set_xlabel(f"forecast horizon ({unit} ahead)")
            ax.grid(alpha=0.3)
        ax_metric.set_title(f"{key.upper()} {group}")
        ax_metric.set_ylabel(f"{metric} ({'higher' if higher_is_better else 'lower'} is better)")
        ax_skill.axhline(0, color="black", linewidth=0.8)
        ax_skill.set_ylabel("skill vs. persistence at same horizon (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), fontsize=9, frameon=False)
    fig.suptitle(f"{key.upper()}: accuracy by forecast horizon")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    print(save_and_open(fig, OUT_DIR / f"{key}_horizon.png"))
    return rows


def _merge_missing(path, run, models, horizon=1):
    """Run only the models (of `models`, all when None) missing from `path`, merge, save."""
    to_train = models
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        done = {m for g in saved.values() for m in g}
        to_train = [m for m in (models or MODEL_NAMES) if m not in done]
        if not to_train:
            print(f"already done ({path})", flush=True)
            return
        print(f"{path}: training only missing models: {to_train}", flush=True)
    results = run(horizon, to_train)
    if path.is_file():
        for group, scores in json.loads(path.read_text(encoding="utf-8")).items():
            results[group] = {**scores, **results[group]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"saved {path}", flush=True)


def run_seeds(key, run, n_seeds, models):
    for seed in range(n_seeds):
        path = SEED_DIR / f"{key}_s{seed}.json"
        h1 = result_path(key, 1)
        if seed == 0 and not path.is_file() and h1.is_file():  # default seed = main horizon-1 run
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(h1.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[{key} seed offset {seed}]", flush=True)
        set_seed_offset(seed)
        try:
            _merge_missing(path, run, models)
        finally:
            set_seed_offset(0)


def summarize_seeds(keys):
    """mean/std/min/max per (dataset, group, method) over the saved seed files."""
    rows = []
    for key in keys:
        scores = {}
        for path in sorted(SEED_DIR.glob(f"{key}_s*.json")):
            for group, by_method in json.loads(path.read_text(encoding="utf-8")).items():
                for method, score in by_method.items():
                    scores.setdefault((group, method), []).append(score)
        for (group, method), vals in scores.items():
            rows.append({"dataset": key, "group": group, "method": method, "n_seeds": len(vals),
                         "mean": round(statistics.mean(vals), 4),
                         "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                         "min": round(min(vals), 4), "max": round(max(vals), 4)})
    if rows:
        out = SEED_DIR / "seed_summary.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for r in rows:
            print(f"{r['dataset']:6} {r['group']:16} {r['method']:22} n={r['n_seeds']} "
                  f"{r['mean']:.4f} +- {r['std']:.4f}  [{r['min']:.4f}, {r['max']:.4f}]")
        print(out)
        for key in keys:
            plot_seeds(key, [r for r in rows if r["dataset"] == key])


def plot_seeds(key, rows):
    """Bar chart of the seed means with +-1 std error bars (one panel per group)."""
    if not rows:
        return
    metric = DATASETS[key][3]
    higher = DATASETS[key][4]
    means, stds = {}, {}
    for r in rows:
        means.setdefault(r["group"], {})[r["method"]] = r["mean"]
        stds.setdefault(r["group"], {})[r["method"]] = r["std"]
    n = sorted({r["n_seeds"] for r in rows if r["method"] not in BASELINES})
    seeds = f"{n[0]}" if len(n) == 1 else f"{n[0]}-{n[-1]}"
    fig = make_barchart(means, f"{key.upper()}: test {metric} by method (mean of {seeds} seeds, error bar = 1 std)",
                        f"{metric} ({'higher' if higher else 'lower'} is better)", errors_by_group=stds)
    print(save_and_open(fig, SEED_DIR / f"{key}_seeds.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=list(DATASETS), help="run one dataset instead of all")
    parser.add_argument("--horizons", type=int, nargs="+", help="override the dataset's horizon list")
    parser.add_argument("--fast", action="store_true", help="skip TabNet, FT-Transformer, TabM, MLP-PLR and all TabPFNs")
    parser.add_argument("--plot-only", action="store_true", help="only redraw charts from saved results")
    parser.add_argument("--seeds", type=int, help="horizon-1 seed-stability check with this many seeds")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, help="train only these models")
    args = parser.parse_args()

    models = [m for m in MODEL_NAMES if m not in SLOW_MODELS] if args.fast else None
    if args.models:
        models = [m for m in args.models if models is None or m in models]
    # Check before any training: an explicit --models list must be fully available (error),
    # a default or --fast run just skips the unavailable optional models (warning).
    if args.plot_only:
        pass
    elif args.models:
        models = select_models(models, MODEL_NAMES)
    else:
        models = select_models(None, models or MODEL_NAMES) or models

    if args.seeds:
        keys = [k for k in DATASETS if args.only in (None, k)]
        if not args.plot_only:
            for key in keys:
                run_seeds(key, DATASETS[key][1], args.seeds, models)
        summarize_seeds(keys)
        return
    all_rows = []
    for key, (horizons, run, unit, metric, higher, persistence_key) in DATASETS.items():
        if args.only not in (None, key):
            continue
        hs = args.horizons or horizons
        if not args.plot_only:
            run_dataset(key, hs, run, models)
        all_rows += plot_dataset(key, horizons, unit, metric, higher, persistence_key) or []

    if all_rows:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / "horizon_results.csv"
        fields = ["dataset", "group", "method", "horizon", "RMSLE", "ROC AUC", "skill_vs_persistence_%"]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, restval="")
            writer.writeheader()
            writer.writerows(all_rows)
        print(out)


if __name__ == "__main__":
    main()
