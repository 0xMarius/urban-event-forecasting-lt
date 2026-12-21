# Model training details

Moved from the README. Evaluation is rolling one-step: test lags use the actual preceding values,
so these are not forecasts made from one fixed origin for the whole test period.
`horizon_experiment.py` covers longer horizons.

TabNet and FT-Transformer stop early on the latest 10% of unique periods in the outer training set (at least one
period), keeping whole periods together regardless of row order. The held-out test set is used only
for final predictions. Regression fits `log1p(count)` and converts back to nonnegative counts; NOTAM
returns the probability of activation.

## TabNet (`src/tabnet_model.py`)

- At most 300 epochs, 30-epoch patience, seed 42, batch size 2048. The batch size is capped for small
  panels and adjusted to avoid a singleton final batch. The best validation weights are kept.
- Classification validates on AUC when both classes occur, otherwise on accuracy.
- Hyperparameters are `TABNET_PARAMS` in each `src/<dataset>_forecast.py`, chosen on validation
  periods by `tune_tabnet.py`. BPC leaf keeps the library defaults because no grid setting beat them.

## FT-Transformer (`src/ft_transformer_model.py`)

Uses the [authors' implementation](https://github.com/yandex-research/rtdl-revisiting-models/tree/main/package),
`rtdl-revisiting-models`.

- Official default architecture: 3 blocks, 192-wide feature tokens, 8 attention heads, ReGLU
  feed-forward layers, attention dropout 0.2, feed-forward dropout 0.1. Not tuned per dataset.
- AdamW, learning rate 1e-4, weight decay 1e-5, the authors' parameter groups, gradient norm clipped at 1.
- Runs on CUDA when available, otherwise on CPU. Seed 42, batch size 256, at most 300 epochs, 30-epoch
  patience; predictions are batched at 1024 rows. No training rows are discarded, including singleton
  final batches (LayerNorm supports them).
- Numerical mean and std use fitting periods only. The checkpoint with the best validation RMSE
  (regression) or AUC (classification) is restored; one-class validation falls back to binary cross-entropy.
- Upstream features, including NVSC's outer-training seasonal profile, are reused as supplied.
- The returned model has `predict(raw_continuous, categorical_ids)`, `history_`, `best_epoch_`,
  `best_validation_score_` and `validation_metric_`. The trainer accepts `max_epochs`, `patience`,
  `batch_size` and `model_kwargs`.

## Newer models

None of these is tuned per dataset: each uses its package or paper defaults. Results are in
[extra-models-and-horizons.md](extra-models-and-horizons.md). All need the `extra-models` extra.

### CatBoost (`src/catboost_model.py`)

- Package defaults: 1000 iterations, depth 6, learning rate chosen by CatBoost, no early stopping
  (so no validation split). Seed 42 plus the seed offset.
- ID columns are declared as `cat_features`, so CatBoost applies ordered target statistics to them.
  `has_time` stays at its default (off), so these statistics use random row permutations rather
  than time order.
- RMSE on `log1p(count)` for the count panels, Logloss for NOTAM.

### TabM and MLP-PLR (`src/tabm_model.py`)

Same validation split, early stopping, epochs, patience and batch size as FT-Transformer.

- **TabM:** 32 BatchEnsemble members, 2 blocks of width 512, dropout 0.1, with piecewise-linear
  embeddings of the numeric features on 48 quantile bins. IDs are one-hot encoded; predictions
  average the members.
- **MLP-PLR:** one MLP, 2 blocks of width 256, dropout 0.1, on periodic numeric embeddings
  (24 dimensions, 48 frequencies), with learned 24-dimensional ID embeddings.
- Both: AdamW (learning rate 2e-3, weight decay 3e-4), gradients clipped at norm 1. On Linux,
  TabM training needs a C compiler (`build-essential`), because Triton compiles a GPU kernel.

### TabPFN (`src/tabpfn_model.py`)

TabPFN has no training loop: the training rows are the context of one forward pass, so there is
no validation split. Three versions run as separate methods: `TabPFN` (2.5), `TabPFN-3.5` and
`TabPFN-4`.

- **Version pinned** through `create_default_for_version`, whatever the installed package's
  default is (`tabpfn` 10.5.0 defaults to 3.5).
- **IDs stay categorical.** They are passed as categorical columns, and the package's
  30-category limit is raised to the largest ID cardinality, so wide IDs (zone, municipality,
  diagnosis) are not silently treated as numbers.
- **Context:** the most recent complete periods that fit the version's cap. The caps are 50,000
  rows for 2.5 and 1,000,000 for 3.5. NVSC lowers the 3.5 cap to 120,000 rows
  (`TABPFN_35_MAX_CONTEXT` in `src/nvsc_forecast.py`), the most that fits a 24 GB GPU; the
  128,464 BPC leaf rows used about 19 GB.
- **Batched prediction:** test rows are predicted in chunks of 20,000. Test rows attend only to
  the context, never to each other, so this does not change the predictions.
- **Weights:** 2.5 and 3.5 weights are gated. Accept each licence once (ux.priorlabs.ai,
  Hugging Face); later runs only read the cached files, so a GPU machine needs the files but not
  the token.
- **TabPFN-4** has no open weights. It runs on Prior Labs' hosted API through
  `scripts/tabpfn4_api_runner.py` in its own `uv` environment, because `tabpfn-client` pins
  scikit-learn below the project's version. The context and test rows are uploaded, and the hosted
  model can change over time, so report the run date.

## Running on CPU

Limit threads in PowerShell to avoid over-subscription:

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
uv run python main.py
```

The MLPs report every 50 epochs, TabNet and FT-Transformer every 25, so large panels can train for
several minutes between messages.
