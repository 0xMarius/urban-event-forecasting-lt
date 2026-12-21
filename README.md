# Forecasting urban events in Lithuania's regions

Term paper code. Does added model complexity (XGBoost, MLPs, TabNet, FT-Transformer, and newer
tabular models: CatBoost, TabM, MLP-PLR, TabPFN) beat simple baselines on Lithuanian open
government data, and do weather and air quality help?

**Report:** [PDF](docs/report/term-paper-Marmakas-Marius.pdf) · [source](docs/report/report.adoc)
**Slides:** [PPTX](docs/slides/urban-forecasting-Marmakas-Marius.pptx) · [source](docs/slides/slides.md)

## Results

Mean ± std over 5 seeds, one step ahead, on the latest 20% of periods.
Source: [seed_summary.csv](results_local/seeds/seed_summary.csv), which covers every method.

| Panel | Predicts | Metric | Best naive baseline | Best original model | Best overall |
|---|---|---|---|---|---|
| BPC category | 112 calls per municipality, type, month | RMSLE ↓ | 0.406 (series mean) | 0.395 ± 0.019 (FT-Transformer) | **0.361 ± 0.004** (TabPFN-3.5) |
| BPC leaf | same, detailed event types | RMSLE ↓ | 0.303 (series mean) | 0.299 ± 0.003 (Embedding MLP) | **0.284 ± 0.001** (TabPFN-4) |
| KET article | traffic offences per article, month | RMSLE ↓ | 0.485 (persistence) | 0.531 ± 0.015 (XGBoost) | **0.461 ± 0.002** (TabPFN-4) |
| KET part | same, article and part | RMSLE ↓ | 0.594 (persistence) | 0.591 ± 0.009 (XGBoost) | same |
| NVSC | disease cases per municipality, diagnosis, month | RMSLE ↓ | 0.365 (persistence) | **0.324 ± 0.001** (XGBoost) | same |
| NOTAM | airspace zone active on a day | ROC AUC ↑ | 0.845 (yesterday) | **0.944 ± 0.0004** (XGBoost) | same |

"Original" is XGBoost, the two MLPs, TabNet and FT-Transformer; "overall" adds CatBoost, TabM,
MLP-PLR and TabPFN-2.5/3.5/4. Bold marks a model that beats the baseline by more than two standard
deviations. Without the newer models, persistence beat every trained model on KET article.
NVSC Regularized MLP has one seed only. NVSC TabPFN-4 has one run per horizon so far (seed 0, API cost),
at horizons 1, 3 and 6: RMSLE 0.332, 0.379 and 0.410 with the full history, behind XGBoost (0.324,
0.365, 0.392) but 9–15% better than persistence. Horizon 12 is still to run.
BPC has only 17 usable months (3 for testing), so treat it as exploratory.

### Longer horizons

One seed per horizon. Source: [horizon_results.csv](results_local/horizon/horizon_results.csv).

| Panel | Horizons | Best method at each horizon | Naive baseline beaten? |
|---|---|---|---|
| BPC category | 1, 2, 3 months | TabPFN-3.5, TabPFN-3.5, TabPFN-4 | Yes, at every horizon |
| BPC leaf | 1, 2, 3 months | TabPFN-4, CatBoost, CatBoost | Yes; at 3 months only by CatBoost (0.292 vs 0.295) |
| KET article | 1, 3, 6, 12 months | TabPFN-4, persistence, TabPFN-3.5, TabPFN-3.5 | Not at 3 months |
| KET part | 1, 3, 6, 12 months | TabPFN-4, persistence, CatBoost, TabPFN-4 | Not at 3 months |
| NVSC | 1, 3, 6, 12 months | XGBoost at every horizon | Yes, 11–19% better than persistence |
| NOTAM | 1, 3, 7 days | XGBoost at every horizon | Yes, by every trained model |

The newer TabPFNs lead on the small panels (KET, BPC), while XGBoost leads on the large ones (NVSC,
NOTAM). Full tables, per-horizon numbers and caveats (TabPFN context caps, the hosted TabPFN-4) are
in [extra-models-and-horizons.md](docs/notes/extra-models-and-horizons.md).

## Where to start reading

1. [main.py](main.py): the whole comparison, one `run_<dataset>` function per dataset.
2. [src/notam_forecast.py](src/notam_forecast.py): the shortest pipeline. The other three follow the same order:
   `load_panel` → `add_features` → split → `naive_*` / `fit_*` → metrics.
3. [src/tabnet_model.py](src/tabnet_model.py) and [src/ft_transformer_model.py](src/ft_transformer_model.py): shared deep models; [src/catboost_model.py](src/catboost_model.py), [src/tabm_model.py](src/tabm_model.py) and [src/tabpfn_model.py](src/tabpfn_model.py) add the extra-models set.
   Settings are explained in [model-training.md](docs/notes/model-training.md); results of the newer models are in
   [extra-models-and-horizons.md](docs/notes/extra-models-and-horizons.md).
4. [tests/](tests): validation splits, batching, horizon features and leakage-sensitive code.

## Layout

| Path | Contents |
|---|---|
| `main.py` | All model comparisons, writes `figures/forecasts/` |
| `horizon_experiment.py` | Longer horizons and the 5-seed check, writes `results_local/` |
| `tune_tabnet.py` | TabNet validation grid, writes `cache/tabnet_tuning.json` |
| `dataset_characteristics.py` | Panel statistics for Table 3 of the report |
| `src/` | Library and per-dataset pipelines (map below) |
| `tests/` | Unit tests |
| `figures/` | Charts by kind: `splits`, `forecasts`, `risk`, `weather`, `maps`; `legacy` has no generator in the current code |
| `results_local/` | Seeds, horizons, history length and correlations (CSV, JSON, PNG) |
| `results_vast/` | Cloud GPU/CPU runs, including the weather experiment and its logs |
| `logs/` | Training logs |
| `scripts/` | Run scripts, TabNet diagnostics, slide-template helpers |
| `docs/report/`, `docs/slides/` | Sources, build scripts and outputs |
| `docs/notes/` | Dataset analyses, method explainers, [literature notes](docs/notes/lit-notes.md) |
| `docs/templates/`, `docs/admin/` | Not included in this repository (university templates and signed forms) |
| `Example_for_ind_project.ipynb` | Separate, self-contained NOTAM notebook |

Local only (not in git): `data/`, most of `cache/`, `tools/` (pandoc), `tmp/`, `archive/` (old scratch files and backups).

### `src/` by role

| Role | Modules |
|---|---|
| Dataset pipelines | `bpc_forecast`, `ket_forecast`, `nvsc_forecast`, `notam_forecast` |
| Shared split and metrics (BPC, KET, NVSC) | `count_panel` |
| Shared models | `regularized_mlp`, `tabnet_model`, `ft_transformer_model`, `catboost_model`, `tabm_model`, `tabpfn_model` |
| Weather experiments | `weather_data`, `bpc_weather_forecast`, `ket_weather_forecast`, `nvsc_weather_forecast` |
| Air quality and correlations | `air_quality_data`, `exog_correlations`, `air_quality_correlations` |
| Other experiments | `nvsc_history_length`, `plot_train_test_split` |
| Utilities | `seeding`, `model_availability`, `prediction_cache`, `scripts/pdf2txt` |

## Running

Run everything from the repository root. Training needs the raw CSVs from get.data.gov.lt in `data/`; the tests do not.

```
uv sync
uv sync --extra pretrained --extra extra-models        # adds CatBoost, TabM, MLP-PLR, TabPFN (name both extras:
                                                       # syncing one removes the other's packages)
uv run python -m unittest discover -s tests

uv run python main.py                                  # all six comparisons
uv run python main.py --only nvsc                      # one dataset
uv run python src/bpc_forecast.py --granularity leaf   # one pipeline, with its risk chart
uv run python src/ket_forecast.py --granularity part
uv run python src/nvsc_weather_forecast.py             # weather experiment
uv run python src/air_quality_correlations.py --dataset all
uv run python horizon_experiment.py --seeds 5          # repeated-seed check
uv run python horizon_experiment.py --plot-only        # redraw charts without training
uv run python horizon_experiment.py --only ket --models TabPFN-4   # one model on one dataset
```

TabPFN-2.5 and TabPFN-3.5 need their gated weights: accept each licence at ux.priorlabs.ai and
download once. TabPFN-4 runs on Prior Labs' hosted API through
[scripts/tabpfn4_api_runner.py](scripts/tabpfn4_api_runner.py), which `uv` runs in its own
environment; it needs a Prior Labs API key (`TABPFN_TOKEN` or the cached tabpfn token) and uploads
the panel rows.

Expected raw files: `IvykiuSavivaldybes.csv`, `IvykiuLaikas.csv`, `IvykiuKlasifikatorius.csv` (BPC), `KetPazeidejas.csv` (KET),
`NVSC.csv` (NVSC), `Apribojimas.csv` (NOTAM), `oras.csv` (weather). `src/air_quality_data.py` downloads air quality itself.

Build the documents with `bash docs/report/build_docx.sh` and `bash docs/slides/build_pptx.sh`.
Both overwrite their output and need pandoc ≥ 3.8.3 (set `PANDOC` to its path).
