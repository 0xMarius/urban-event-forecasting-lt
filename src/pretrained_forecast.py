"""
Zero-shot forecasts from pretrained time-series models (Chronos-3, TimesFM-3).
=============================================================================
Answers: does a large pretrained forecaster, never trained on these data,
beat persistence, the classical baselines and the trained models?

Same rows and protocol as everything else: each test month of each series is
forecast one step ahead from all observed values before it (rolling origin).
The scored rows are the main pipelines' test rows, so RMSLE is comparable with
results_local/seeds/seed_summary.csv and results_local/classical_baselines/.

Settings, fixed before each model's first run:
  input     raw counts; the models scale each series themselves
  forecast  the median. Quantiles are unchanged by log1p, so the median is the
            natural point forecast for RMSLE.
  chronos3  amazon/chronos-3 (chronos-forecasting 3.0.0), default options
            otherwise (integer snapping and clipping at 0 for count contexts).
            variants  univariate: cross_learning=False, each series forecast on
                        its own, independent of batching.
                      cross: cross_learning=True (the model's default). Each batch
                        holds different series at the same forecast month, sorted
                        by series, so series share information but never see
                        later months.
  timesfm3  google/timesfm-3.0-pytorch (timesfm 3.0.2), TimesFM3Evaluator with its
            benchmark defaults: symmetric averaging (forecast x and -x, average),
            sorted quantiles, clipping at 0 for non-negative contexts.
            variants  univariate: univariate=True, one query per series, no
                        covariates.
            The weights are under the TimesFM Non-Commercial License v1.0
            (non-commercial, non-production use).
The forecasts are deterministic apart from GPU floating-point effects; one run.
Test predictions are saved to results_local/predictions/ (src/prediction_store.py).

Needs the optional dependency group:
    uv run --extra pretrained python src/pretrained_forecast.py
    uv run --extra pretrained python src/pretrained_forecast.py --models timesfm3 --panels nvsc
    uv run --extra pretrained python src/pretrained_forecast.py --panels ket_article --variants univariate
    uv run --extra pretrained python src/pretrained_forecast.py --plot-only
The first run downloads each model from the Hugging Face Hub. Rows already in
results.csv (same panel, model and variant) are skipped.
"""

import argparse
import csv
import dataclasses
import json
import struct
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if __package__:
    from .classical_baselines import PANELS, predictions_frame, score_against_test, series_arrays
    from .count_panel import mae, naive_persistence, rmse, rmsle, time_split
    from .prediction_store import save_predictions
else:  # direct execution: python src/pretrained_forecast.py
    from classical_baselines import PANELS, predictions_frame, score_against_test, series_arrays
    from count_panel import mae, naive_persistence, rmse, rmsle, time_split
    from prediction_store import save_predictions

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Lithuanian labels on a cp1252 console

OUT_DIR = Path("results_local/pretrained")
RESULTS_CSV = OUT_DIR / "results.csv"
PLOT_PATH = OUT_DIR / "pretrained_forecast.png"
SEED_SUMMARY = Path("results_local/seeds/seed_summary.csv")
CLASSICAL_CSV = Path("results_local/classical_baselines/results.csv")

DEFAULT_PANELS = ["bpc_category", "bpc_leaf", "ket_article", "ket_part"]
BATCH_SIZE = 128
CSV_COLUMNS = ["panel", "model", "variant", "rmsle", "mae", "rmse", "skill_vs_persistence",
               "persistence_rmsle", "n_test", "seconds", "device"]


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# Chronos-3
# =============================================================================

def load_chronos3(model_id):
    from chronos import Chronos3Pipeline
    device = _device()
    return Chronos3Pipeline.from_pretrained(model_id, device_map=device), device


def rolling_items(series):
    """One context per (series, test month): the counts before that month.
    Returned sorted by forecast month, then by series, so a batch holds one month."""
    items = []
    for s, (_, counts, n_train, test_periods) in enumerate(series):
        for pos in range(len(counts) - n_train):
            items.append((test_periods[pos], s, pos, counts[:n_train + pos]))
    items.sort(key=lambda t: (t[0], t[1]))
    return items


def forecast_chronos3(pipeline, series, variant):
    cross_learning = {"univariate": False, "cross": True}[variant]
    items = rolling_items(series)
    medians = [np.zeros(len(c) - n) for _, c, n, _ in series]
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start:start + BATCH_SIZE]
        quantiles, _ = pipeline.predict_quantiles(
            [np.asarray(ctx, dtype=np.float32) for *_, ctx in batch], prediction_length=1,
            quantile_levels=[0.5], batch_size=BATCH_SIZE, cross_learning=cross_learning)
        for (_, s, pos, _), q in zip(batch, quantiles):
            medians[s][pos] = float(q.detach().float().cpu().reshape(-1)[0])
    return [np.clip(m, 0, None) for m in medians]


# =============================================================================
# TimesFM-3
# =============================================================================

_SAFETENSORS_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}


def _read_safetensors_into(state, path):
    """Copy a .safetensors file into an existing state dict, one tensor at a time,
    with plain file reads. The official loaders memory-map the whole file, and on
    Windows a copy-on-write mapping is charged in full against the commit limit:
    with a small page file that crashes (access violation / os error 1455)."""
    import torch
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        missing, unexpected = set(state) - set(header), set(header) - set(state)
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {sorted(missing)}, unexpected {sorted(unexpected)}")
        with torch.no_grad():
            for key, spec in header.items():
                start, end = spec["data_offsets"]
                fh.seek(8 + n + start)
                dtype = getattr(torch, _SAFETENSORS_DTYPES[spec["dtype"]])
                src = torch.frombuffer(bytearray(fh.read(end - start)), dtype=dtype).reshape(spec["shape"])
                state[key].copy_(src)


def load_timesfm3(model_id):
    """TimesFM3Evaluator whose model is built on the device and filled with
    _read_safetensors_into, instead of TimesFM3Torch.from_pretrained. The config
    sync after loading copies timesfm 3.0.2's TimesFM3Forecaster._init_model."""
    import torch
    from huggingface_hub import hf_hub_download
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    from timesfm3.torch.model import TimesFM3Torch

    class Evaluator(TimesFM3Evaluator):
        def _init_model(self):
            self.device = torch.device(self.config.device)
            with open(hf_hub_download(model_id, "config.json"), encoding="utf-8") as f:
                model_config = json.load(f)
            with self.device:
                model = TimesFM3Torch(**model_config)
            _read_safetensors_into(model.state_dict(), hf_hub_download(model_id, "model.safetensors"))
            median_q_idx = self.config.median_quantile_index
            if median_q_idx >= len(model.quantiles):
                median_q_idx = len(model.quantiles) // 2
            self.config = dataclasses.replace(
                self.config,
                input_patch_length=model.input_patch_len,
                output_patch_length=model.output_patch_len,
                quantiles=list(model.quantiles),
                median_quantile_index=median_q_idx,
                residual_block_config=model.residual_block_config,
                transformer_config=model.transformer_config,
                use_variate_attention=model.use_variate_attention,
                value_clip=model.value_clip,
                use_stitching=model.use_stitching,
                use_linear_detrending=model.use_linear_detrending,
                linear_detrending_threshold=model.linear_detrending_threshold,
                use_iterative_cpm_revin=model.use_iterative_cpm_revin,
                use_frozen_running_stats=model.use_frozen_running_stats,
                input_transform=model.input_transform,
            )
            self.model = model.to(self.device).eval()

    device = _device()
    config = ModelConfig(checkpoint_path=model_id, per_core_batch_size=BATCH_SIZE, device=device)
    return Evaluator(config), device


def forecast_timesfm3(forecaster, series, variant):
    assert variant == "univariate"
    items = rolling_items(series)
    medians = [np.zeros(len(c) - n) for _, c, n, _ in series]
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start:start + BATCH_SIZE]
        outputs = forecaster.predict_batch(
            [np.asarray(ctx, dtype=np.float32) for *_, ctx in batch], horizon=1, univariate=True)
        for (_, s, pos, _), out in zip(batch, outputs):
            medians[s][pos] = float(np.asarray(out.forecast).reshape(-1)[0])
    return [np.clip(m, 0, None) for m in medians]


# name -> (Hugging Face id, display name, loader, forecast function, variants)
MODELS = {
    "chronos3": ("amazon/chronos-3", "Chronos-3", load_chronos3, forecast_chronos3, ["univariate", "cross"]),
    "timesfm3": ("google/timesfm-3.0-pytorch", "TimesFM-3", load_timesfm3, forecast_timesfm3, ["univariate"]),
}
DISPLAY = {model_id: display for model_id, display, *_ in MODELS.values()}
VARIANTS = sorted({v for *_, variants in MODELS.values() for v in variants})


def run(models, panels, variants):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            done = {(r["panel"], r["model"], r["variant"]) for r in csv.DictReader(f)}
    new_file = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0

    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        for model_name in models:
            model_id, display, load, forecast, model_variants = MODELS[model_name]
            todo = {name: [v for v in variants if v in model_variants and (name, model_id, v) not in done]
                    for name in panels}
            if not any(todo.values()):
                continue
            model, device = load(model_id)
            print(f"\n##### {model_id} on {device}", flush=True)
            for name in panels:
                if not todo[name]:
                    continue
                print(f"\n=== {name} ===", flush=True)
                panel, features, keys = PANELS[name][0]()
                _, test = time_split(features)
                series = series_arrays(panel, keys, test["period"].min())
                y_true = test["count"].to_numpy().astype(float)
                persistence_rmsle = rmsle(naive_persistence(test), y_true)
                for variant in todo[name]:
                    t0 = time.perf_counter()
                    preds = forecast(model, series, variant)
                    pred, y = score_against_test(test, predictions_frame(series, preds, keys), keys)
                    value, seconds = rmsle(pred, y), time.perf_counter() - t0
                    save_predictions(name, f"{display} {variant}", test, pred, keys)
                    writer.writerow({"panel": name, "model": model_id, "variant": variant, "rmsle": value,
                                     "mae": mae(pred, y), "rmse": rmse(pred, y),
                                     "skill_vs_persistence": 1.0 - value / persistence_rmsle,
                                     "persistence_rmsle": persistence_rmsle, "n_test": len(y),
                                     "seconds": f"{seconds:.1f}", "device": device})
                    f.flush()
                    print(f"  {display} {variant:<10} rmsle={value:.4f} (persistence {persistence_rmsle:.4f}) "
                          f"[{seconds:.0f}s]", flush=True)
            del model
            _free_gpu()


def _free_gpu():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Chart: naive, classical, best trained and pretrained per panel
# =============================================================================

NAIVE = {"persistence", "series-mean", "seasonal"}
KIND_COLORS = {"naive": "#9ca3af", "classical": "#0d9488", "trained": "#2563eb", "pretrained": "#9333ea"}


def plot():
    res = pl.read_csv(RESULTS_CSV)
    ref = pl.read_csv(SEED_SUMMARY) if SEED_SUMMARY.exists() else None
    classical = pl.read_csv(CLASSICAL_CSV) if CLASSICAL_CSV.exists() else None
    panels = [p for p in PANELS if p in res["panel"].unique().to_list()]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.0 * len(panels) + 0.6), squeeze=False)
    for ax, name in zip(axes[:, 0], panels):
        bars = []  # (label, value, std, kind)
        if ref is not None:
            dataset, group = PANELS[name][1]
            r = ref.filter((pl.col("dataset") == dataset) & (pl.col("group") == group))
            for row in r.filter(pl.col("method").is_in(["persistence", "series-mean"])).iter_rows(named=True):
                bars.append((row["method"], row["mean"], 0.0, "naive"))
            trained = r.filter(~pl.col("method").is_in(list(NAIVE))).sort("mean")
            if trained.height:
                best = trained.row(0, named=True)
                bars.append((f"{best['method']} (best trained)", best["mean"], best["std"], "trained"))
        if classical is not None:
            c = classical.filter(pl.col("panel") == name).sort("rmsle")
            if c.height:
                best = c.row(0, named=True)
                bars.append((f"{best['method']} (best classical)", best["rmsle"], 0.0, "classical"))
        for row in res.filter(pl.col("panel") == name).iter_rows(named=True):
            bars.append((f"{DISPLAY.get(row['model'], row['model'])}, {row['variant']}", row["rmsle"], 0.0,
                         "pretrained"))
        bars.sort(key=lambda b: b[1])
        y = np.arange(len(bars))
        ax.barh(y, [b[1] for b in bars], height=0.7, color=[KIND_COLORS[b[3]] for b in bars])
        for yi, b in zip(y, bars):
            if b[2] > 0:
                ax.errorbar(b[1], yi, xerr=b[2], color="#374151", capsize=2, linewidth=1)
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
    fig.legend(handles, ["naive", "best classical", "best trained (5 seeds)", "pretrained, zero-shot"],
               loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"wrote {PLOT_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--panels", nargs="+", choices=list(PANELS), default=DEFAULT_PANELS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS,
                        help="a model runs only the variants it has (TimesFM-3: univariate)")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(args.models, args.panels, args.variants)
    if not RESULTS_CSV.exists():
        sys.exit(f"{RESULTS_CSV} not found: run without --plot-only first")
    print(pl.read_csv(RESULTS_CSV))
    plot()


if __name__ == "__main__":
    main()
