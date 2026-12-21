"""

Runs BPC, KET, NOTAM, and NVSC forecast comparison bar charts.
Using naive-baseline, XGBoost, embedding-MLP, regularized-MLP, TabNet, and FT-Transformer pipeline(s).
Plots the metric scores in bar charts.
RMSLE for BPC/KET/NVSC, ROC AUC for NOTAM.
BPC and KET datasets have two levels of granularity (BPC: category/leaf, KET: article/part),
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.model_availability import select_models
from src.bpc_forecast import GRANULARITIES as BPC_GRANULARITIES
from src.bpc_forecast import add_features as bpc_add_features
from src.bpc_forecast import fit_embedding_mlp as bpc_fit_embedding_mlp
from src.bpc_forecast import fit_regularized_mlp as bpc_fit_regularized_mlp
from src.bpc_forecast import fit_tabnet as bpc_fit_tabnet
from src.bpc_forecast import fit_ft_transformer as bpc_fit_ft_transformer
from src.bpc_forecast import fit_catboost as bpc_fit_catboost
from src.bpc_forecast import fit_tabm as bpc_fit_tabm
from src.bpc_forecast import fit_mlp_plr as bpc_fit_mlp_plr
from src.bpc_forecast import fit_tabpfn as bpc_fit_tabpfn
from src.bpc_forecast import fit_xgboost as bpc_fit_xgboost
from src.bpc_forecast import load_panel as bpc_load_panel
from src.bpc_forecast import naive_persistence as bpc_naive_persistence
from src.bpc_forecast import naive_series_mean as bpc_naive_series_mean
from src.bpc_forecast import rmsle as bpc_rmsle
from src.bpc_forecast import split_point as bpc_split_point
from src.bpc_forecast import time_split as bpc_time_split
from src.ket_forecast import GRANULARITIES as KET_GRANULARITIES
from src.ket_forecast import add_features as ket_add_features
from src.ket_forecast import fit_embedding_mlp as ket_fit_embedding_mlp
from src.ket_forecast import fit_regularized_mlp as ket_fit_regularized_mlp
from src.ket_forecast import fit_tabnet as ket_fit_tabnet
from src.ket_forecast import fit_ft_transformer as ket_fit_ft_transformer
from src.ket_forecast import fit_catboost as ket_fit_catboost
from src.ket_forecast import fit_tabm as ket_fit_tabm
from src.ket_forecast import fit_mlp_plr as ket_fit_mlp_plr
from src.ket_forecast import fit_tabpfn as ket_fit_tabpfn
from src.ket_forecast import fit_xgboost as ket_fit_xgboost
from src.ket_forecast import load_panel as ket_load_panel
from src.ket_forecast import naive_persistence as ket_naive_persistence
from src.ket_forecast import naive_series_mean as ket_naive_series_mean
from src.ket_forecast import rmsle as ket_rmsle
from src.ket_forecast import split_point as ket_split_point
from src.ket_forecast import time_split as ket_time_split
from src.notam_forecast import add_features as notam_add_features
from src.notam_forecast import classification_metrics
from src.notam_forecast import fit_embedding_mlp as notam_fit_embedding_mlp
from src.notam_forecast import fit_regularized_mlp as notam_fit_regularized_mlp
from src.notam_forecast import fit_tabnet as notam_fit_tabnet
from src.notam_forecast import fit_ft_transformer as notam_fit_ft_transformer
from src.notam_forecast import fit_catboost as notam_fit_catboost
from src.notam_forecast import fit_tabm as notam_fit_tabm
from src.notam_forecast import fit_mlp_plr as notam_fit_mlp_plr
from src.notam_forecast import fit_tabpfn as notam_fit_tabpfn
from src.notam_forecast import fit_xgboost as notam_fit_xgboost
from src.notam_forecast import load_panel as notam_load_panel
from src.notam_forecast import naive_always_inactive, naive_yesterday, naive_zone_rate
from src.notam_forecast import split_point as notam_split_point
from src.notam_forecast import time_split as notam_time_split
from src.nvsc_forecast import add_features as nvsc_add_features
from src.nvsc_forecast import add_seasonal_profile as nvsc_add_seasonal_profile
from src.nvsc_forecast import fit_embedding_mlp as nvsc_fit_embedding_mlp
from src.nvsc_forecast import fit_regularized_mlp as nvsc_fit_regularized_mlp
from src.nvsc_forecast import fit_tabnet as nvsc_fit_tabnet
from src.nvsc_forecast import fit_ft_transformer as nvsc_fit_ft_transformer
from src.nvsc_forecast import fit_catboost as nvsc_fit_catboost
from src.nvsc_forecast import fit_tabm as nvsc_fit_tabm
from src.nvsc_forecast import fit_mlp_plr as nvsc_fit_mlp_plr
from src.nvsc_forecast import fit_tabpfn as nvsc_fit_tabpfn
from src.nvsc_forecast import fit_xgboost as nvsc_fit_xgboost
from src.nvsc_forecast import load_panel as nvsc_load_panel
from src.nvsc_forecast import naive_persistence as nvsc_naive_persistence
from src.nvsc_forecast import naive_seasonal as nvsc_naive_seasonal
from src.nvsc_forecast import naive_series_mean as nvsc_naive_series_mean
from src.nvsc_forecast import rmsle as nvsc_rmsle
from src.nvsc_forecast import save_nvsc_predictions
from src.nvsc_forecast import split_point as nvsc_split_point
from src.nvsc_forecast import time_split as nvsc_time_split
from src.seeding import offset_seed

# Chart coloring: 
# baselines in gray, models in blue (XGBoost), red (embedding MLP), green (regularized MLP), purple (TabNet), amber (FT-Transformer).
METHOD_COLORS = {
    "persistence": "#9ca3af",
    "series-mean": "#6b7280",
    "seasonal": "#d1d5db",
    "always-inactive": "#d1d5db",
    "yesterday-persistence": "#9ca3af",
    "zone-rate": "#6b7280",
    "XGBoost": "#2563eb",
    "Embedding MLP": "#dc2626",
    "Regularized MLP": "#16a34a",
    "TabNet": "#9333ea",
    "FT-Transformer": "#f59e0b",
    "CatBoost": "#0891b2",
    "TabM": "#be185d",
    "MLP-PLR": "#65a30d",
    "TabPFN": "#78350f",
    "TabPFN-3.5": "#d97706",
    "TabPFN-4": "#7c3aed",
}


BASE_MODEL_NAMES = ["XGBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer"]
MODEL_NAMES = BASE_MODEL_NAMES + ["CatBoost", "TabM", "MLP-PLR", "TabPFN", "TabPFN-3.5", "TabPFN-4"]


def _features_and_split(add_features, split_point, time_split, args, kwargs, horizon):
    """add_features at `horizon`, then split. For horizon > 1 the boundary is pinned to the
    horizon=1 split point: longer horizons need a longer warm-up, which would otherwise move
    the 20% boundary and score different horizons on different target periods."""
    features = add_features(*args, horizon=horizon, **kwargs)
    split = None
    if horizon > 1:
        split = split_point(add_features(*args, horizon=1, **kwargs)[0])
    train, test = time_split(features[0], split_period=split)
    return features[1:], train, test


def _fit_selected(fitters, models):
    """Run the model fitters whose names are in `models` (all when None), in MODEL_NAMES order."""
    preds = {}
    for name in MODEL_NAMES:
        if models is not None and name not in models:
            continue
        print(f"training {name}...", flush=True)
        preds[name] = fitters[name]()[0]
    return preds


def run_bpc(granularity, horizon=1, models=None):
    label_col = BPC_GRANULARITIES[granularity]["label_col"]
    min_total = BPC_GRANULARITIES[granularity]["min_total"]
    print(f"BPC forecast ({granularity}, horizon {horizon})")

    panel, categories, municipalities = bpc_load_panel(label_col=label_col, min_category_total=min_total)
    (muni_ids, cat_ids), train, test = _features_and_split(
        bpc_add_features, bpc_split_point, bpc_time_split,
        (panel, categories, municipalities), {"label_col": label_col}, horizon)
    y_test = test["count"].to_numpy().astype(float)

    preds = _fit_selected({
        "XGBoost": lambda: bpc_fit_xgboost(train, test),
        "Embedding MLP": lambda: bpc_fit_embedding_mlp(train, test, muni_ids, cat_ids),
        "Regularized MLP": lambda: bpc_fit_regularized_mlp(train, test, muni_ids, cat_ids),
        "TabNet": lambda: bpc_fit_tabnet(train, test, muni_ids, cat_ids, granularity=granularity),
        "FT-Transformer": lambda: bpc_fit_ft_transformer(train, test, muni_ids, cat_ids),
        "CatBoost": lambda: bpc_fit_catboost(train, test),
        "TabM": lambda: bpc_fit_tabm(train, test, muni_ids, cat_ids),
        "MLP-PLR": lambda: bpc_fit_mlp_plr(train, test, muni_ids, cat_ids),
        "TabPFN": lambda: bpc_fit_tabpfn(train, test, muni_ids, cat_ids),
        "TabPFN-3.5": lambda: bpc_fit_tabpfn(train, test, muni_ids, cat_ids, version="v3.5"),
        "TabPFN-4": lambda: bpc_fit_tabpfn(train, test, muni_ids, cat_ids, version="v4"),
    }, models)

    return {
        "persistence": bpc_rmsle(bpc_naive_persistence(test), y_test),
        "series-mean": bpc_rmsle(bpc_naive_series_mean(train, test), y_test),
        **{name: bpc_rmsle(pred, y_test) for name, pred in preds.items()},
    }


def run_ket(granularity, horizon=1, models=None):
    min_total = KET_GRANULARITIES[granularity]["min_total"]
    print(f"\nKET forecast ({granularity}, horizon {horizon})")

    panel, labels = ket_load_panel(granularity=granularity, min_total=min_total)
    (label_ids,), train, test = _features_and_split(
        ket_add_features, ket_split_point, ket_time_split,
        (panel, labels), {"granularity": granularity}, horizon)
    y_test = test["count"].to_numpy().astype(float)

    preds = _fit_selected({
        "XGBoost": lambda: ket_fit_xgboost(train, test),
        "Embedding MLP": lambda: ket_fit_embedding_mlp(train, test, label_ids),
        "Regularized MLP": lambda: ket_fit_regularized_mlp(train, test, label_ids),
        "TabNet": lambda: ket_fit_tabnet(train, test, label_ids, granularity=granularity),
        "FT-Transformer": lambda: ket_fit_ft_transformer(train, test, label_ids),
        "CatBoost": lambda: ket_fit_catboost(train, test),
        "TabM": lambda: ket_fit_tabm(train, test, label_ids),
        "MLP-PLR": lambda: ket_fit_mlp_plr(train, test, label_ids),
        "TabPFN": lambda: ket_fit_tabpfn(train, test, label_ids),
        "TabPFN-3.5": lambda: ket_fit_tabpfn(train, test, label_ids, version="v3.5"),
        "TabPFN-4": lambda: ket_fit_tabpfn(train, test, label_ids, version="v4"),
    }, models)

    return {
        "persistence": ket_rmsle(ket_naive_persistence(test), y_test),
        "series-mean": ket_rmsle(ket_naive_series_mean(train, test), y_test),
        **{name: ket_rmsle(pred, y_test) for name, pred in preds.items()},
    }


def run_notam(horizon=1, models=None):
    print(f"\n=== NOTAM forecast (horizon {horizon}) ===")

    panel = notam_load_panel()
    (zone_ids,), train, test = _features_and_split(
        notam_add_features, notam_split_point, notam_time_split, (panel,), {}, horizon)
    y_test = test["active"].to_numpy().astype(float)

    def auc(y_prob):
        return classification_metrics(y_test, y_prob)["roc_auc"]

    preds = _fit_selected({
        "XGBoost": lambda: notam_fit_xgboost(train, test, zone_ids),
        "Embedding MLP": lambda: notam_fit_embedding_mlp(train, test, zone_ids),
        "Regularized MLP": lambda: notam_fit_regularized_mlp(train, test, zone_ids),
        "TabNet": lambda: notam_fit_tabnet(train, test, zone_ids),
        "FT-Transformer": lambda: notam_fit_ft_transformer(train, test, zone_ids),
        "CatBoost": lambda: notam_fit_catboost(train, test, zone_ids),
        "TabM": lambda: notam_fit_tabm(train, test, zone_ids),
        "MLP-PLR": lambda: notam_fit_mlp_plr(train, test, zone_ids),
        "TabPFN": lambda: notam_fit_tabpfn(train, test, zone_ids),
        "TabPFN-3.5": lambda: notam_fit_tabpfn(train, test, zone_ids, version="v3.5"),
        "TabPFN-4": lambda: notam_fit_tabpfn(train, test, zone_ids, version="v4"),
    }, models)

    return {
        "always-inactive": auc(naive_always_inactive(test)),
        "yesterday-persistence": auc(naive_yesterday(test)),
        "zone-rate": auc(naive_zone_rate(train, test)),
        **{name: auc(prob) for name, prob in preds.items()},
    }


def run_nvsc(horizon=1, models=None):
    print(f"\n=== NVSC forecast (horizon {horizon}) ===")

    panel, diagnoses, municipalities = nvsc_load_panel()
    (muni_ids, diag_ids), train, test = _features_and_split(
        nvsc_add_features, nvsc_split_point, nvsc_time_split,
        (panel, diagnoses, municipalities), {}, horizon)
    train, test = nvsc_add_seasonal_profile(train, test)
    y_test = test["count"].to_numpy().astype(float)

    preds = _fit_selected({
        "XGBoost": lambda: nvsc_fit_xgboost(train, test),
        "Embedding MLP": lambda: nvsc_fit_embedding_mlp(train, test, muni_ids, diag_ids),
        "Regularized MLP": lambda: nvsc_fit_regularized_mlp(train, test, muni_ids, diag_ids),
        "TabNet": lambda: nvsc_fit_tabnet(train, test, muni_ids, diag_ids),
        "FT-Transformer": lambda: nvsc_fit_ft_transformer(train, test, muni_ids, diag_ids),
        "CatBoost": lambda: nvsc_fit_catboost(train, test),
        "TabM": lambda: nvsc_fit_tabm(train, test, muni_ids, diag_ids),
        "MLP-PLR": lambda: nvsc_fit_mlp_plr(train, test, muni_ids, diag_ids),
        "TabPFN": lambda: nvsc_fit_tabpfn(train, test, muni_ids, diag_ids),
        "TabPFN-3.5": lambda: nvsc_fit_tabpfn(train, test, muni_ids, diag_ids, version="v3.5"),
        "TabPFN-4": lambda: nvsc_fit_tabpfn(train, test, muni_ids, diag_ids, version="v4"),
    }, models)

    # The risk-breakdown cache describes the main one-step, default-seed run of the five original models.
    if horizon == 1 and all(name in preds for name in BASE_MODEL_NAMES) and offset_seed(0) == 0:
        save_nvsc_predictions(test, *(preds[name] for name in BASE_MODEL_NAMES))

    return {
        "persistence": nvsc_rmsle(nvsc_naive_persistence(test), y_test),
        "seasonal": nvsc_rmsle(nvsc_naive_seasonal(test), y_test),
        "series-mean": nvsc_rmsle(nvsc_naive_series_mean(train, test), y_test),
        **{name: nvsc_rmsle(pred, y_test) for name, pred in preds.items()},
    }


def plot_bars(ax, results, title, ylabel, fmt="%.3f", errors=None):
    """errors: optional {method: std} drawn as error bars (methods missing from it get none)."""
    methods = list(results.keys())
    values = [results[m] for m in methods]
    colors = [METHOD_COLORS.get(m, "#9ca3af") for m in methods]
    yerr = [(errors or {}).get(m, 0.0) for m in methods] if errors else None
    bars = ax.bar(methods, values, color=colors, yerr=yerr, capsize=3 if errors else 0,
                  error_kw={"elinewidth": 1, "ecolor": "#374151"})
    ax.bar_label(bars, labels=[fmt % v for v in values], fontsize=8, padding=2 if not errors else 6)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def make_barchart(results_by_group, suptitle, ylabel, fmt="%.3f", errors_by_group=None):
    """
    results_by_group: dict mapping group names to {method: score} dicts.
    errors_by_group: optional matching {group: {method: std}} for error bars.
    """
    num_groups = len(results_by_group)
    fig, axes = plt.subplots(1, num_groups, figsize=(7 * num_groups, 4.8), squeeze=False)
    
    errors_by_group = errors_by_group or {}
    all_tops = [score + errors_by_group.get(g, {}).get(m, 0.0)
                for g, group_results in results_by_group.items() for m, score in group_results.items()]
    y_max = max(all_tops) * 1.15
    
    for ax, (group_name, method_scores) in zip(axes[0], results_by_group.items()):
        plot_bars(ax, method_scores, group_name, ylabel, fmt=fmt, errors=errors_by_group.get(group_name))
        ax.set_ylim(0, y_max)
    
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def save_and_open(fig, path):
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    # webbrowser.open(out.as_uri())
    return out


def print_results(name, results_by_group):
    for group_label, results in results_by_group.items():
        print(f"{name} {group_label}:", flush=True)
        for method, value in results.items():
            print(f"  {method}: {value:.4f}", flush=True)


RMSLE = "RMSLE (lower is better)"
COMPARISONS = {
    "bpc": (lambda m: {g: run_bpc(g, models=m) for g in BPC_GRANULARITIES}, "emergency-call", "RMSLE", RMSLE),
    "ket": (lambda m: {g: run_ket(g, models=m) for g in KET_GRANULARITIES}, "traffic-offence", "RMSLE", RMSLE),
    "notam": (lambda m: {"zone-activation": run_notam(models=m)}, "zone-activation", "ROC AUC", "ROC AUC (higher is better)"),
    "nvsc": (lambda m: {"diagnosis-count": run_nvsc(models=m)}, "infectious-disease", "RMSLE", RMSLE),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(COMPARISONS), default=None,
                        help="run only this comparison (default: run all)")
    args = parser.parse_args()
    models = select_models(None, MODEL_NAMES)  # skip unavailable optional models up front

    for key, (run, subject, metric, ylabel) in COMPARISONS.items():
        if args.only not in (None, key):
            continue
        results = run(models)
        print_results(key.upper(), results)
        fig = make_barchart(results, f"{key.upper()} {subject} forecast: {metric} by method", ylabel)
        print(save_and_open(fig, f"figures/forecasts/{key}_forecast.png"))


if __name__ == "__main__":
    main()
