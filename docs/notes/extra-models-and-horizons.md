# Extra tabular models and longer horizons

Results of the extra-models round (December 2026): CatBoost, TabM, MLP-PLR and three TabPFN
versions, added to every panel next to the original set (XGBoost, Embedding MLP, Regularized MLP,
TabNet, FT-Transformer). Model settings are in [model-training.md](model-training.md); why these
models were picked is in [tabular-dataset-dl-methods.md](tabular-dataset-dl-methods.md).

Sources: [seed_summary.csv](../../results_local/seeds/seed_summary.csv) (5 seeds, one step ahead)
and [horizon_results.csv](../../results_local/horizon/horizon_results.csv) (one seed per horizon).
Lower RMSLE is better; NOTAM reports ROC AUC, where higher is better.

## Main finding

- **Small panels (KET, BPC): TabPFN-3.5 and TabPFN-4 are the best methods.** On KET article they
  are the only methods that beat persistence one step ahead. The original models beat the best
  naive baseline on these panels only within two standard deviations (FT-Transformer and
  Embedding MLP on BPC, XGBoost on KET part), or not at all (KET article).
- **Large panels (NVSC, NOTAM): XGBoost stays best at every horizon.** On NOTAM, TabPFN-2.5,
  TabPFN-4 and CatBoost come within 0.003 AUC. On NVSC the local TabPFNs see only a slice of the
  history and fall behind persistence, while TabPFN-4 with the full history beats persistence at
  1, 3 and 6 months and comes second at 1 month (0.332 against XGBoost 0.324, seed 0; see Caveats).
- **The gain over naive baselines usually grows with the horizon**, because persistence degrades
  fastest. The exception is KET at 3 months, where persistence beats every model.

## One step ahead, 5 seeds

Mean ± standard deviation over seed offsets 0–4. Bold marks the best method per panel. A dash
means the method does not apply or was not run.

| Method | BPC category | BPC leaf | KET article | KET part | NVSC | NOTAM (AUC) |
|---|---|---|---|---|---|---|
| persistence | 0.449 | 0.353 | 0.485 | 0.594 | 0.365 | – |
| seasonal | – | – | – | – | 0.490 | – |
| series mean | 0.406 | 0.303 | 0.855 | 1.998 | 0.625 | – |
| yesterday persistence | – | – | – | – | – | 0.8445 |
| zone rate | – | – | – | – | – | 0.7466 |
| XGBoost | 0.435 ± 0.006 | 0.323 ± 0.002 | 0.531 ± 0.015 | **0.591 ± 0.009** | **0.324 ± 0.001** | **0.9435 ± 0.0004** |
| Embedding MLP | 0.432 ± 0.019 | 0.299 ± 0.003 | 0.765 ± 0.040 | 1.114 ± 0.035 | 0.337 ± 0.004 | 0.9358 ± 0.0020 |
| Regularized MLP | 0.516 ± 0.012 | 0.352 ± 0.001 | 1.138 ± 0.648 | 1.226 ± 0.038 | 0.382 (1 seed) | 0.9332 ± 0.0017 |
| TabNet | 0.712 ± 0.134 | 0.870 ± 0.207 | 0.788 ± 0.070 | 1.295 ± 0.153 | 0.334 ± 0.009 | 0.9284 ± 0.0024 |
| FT-Transformer | 0.395 ± 0.019 | 0.303 ± 0.010 | 0.808 ± 0.050 | 1.137 ± 0.055 | 0.346 ± 0.002 | 0.9359 ± 0.0020 |
| CatBoost | 0.415 ± 0.013 | 0.323 ± 0.010 | 0.508 ± 0.011 | 0.598 ± 0.004 | 0.371 ± 0.003 | 0.9405 ± 0.0002 |
| TabM | 0.470 ± 0.012 | 0.330 ± 0.030 | 0.781 ± 0.301 | 0.784 ± 0.073 | 0.351 ± 0.007 | 0.9345 ± 0.0028 |
| MLP-PLR | 0.396 ± 0.027 | 0.310 ± 0.016 | 0.788 ± 0.049 | 1.264 ± 0.052 | 0.358 ± 0.005 | 0.9341 ± 0.0024 |
| TabPFN-2.5 | 0.387 ± 0.003 | 0.382 ± 0.007 | 0.541 ± 0.011 | 0.638 ± 0.006 | 0.412 ± 0.003 | 0.9427 ± 0.0010 |
| TabPFN-3.5 | **0.361 ± 0.004** | 0.289 ± 0.001 | 0.469 ± 0.004 | 0.594 ± 0.004 | 0.415 ± 0.001 | 0.9339 ± 0.0008 |
| TabPFN-4 | 0.380 ± 0.007 | **0.284 ± 0.001** | **0.461 ± 0.002** | 0.592 ± 0.003 | – | 0.9420 ± 0.0006 |

In the code and result files, TabPFN-2.5 is the method named `TabPFN`.

## Longer horizons

One seed per horizon, scored on the same test periods as horizon 1. "Original" is the best of
XGBoost, the two MLPs, TabNet and FT-Transformer; "extra" is the best of the models added in this
round. Bold marks the best entry in each row. The last column counts trained models that beat the
best naive baseline.

### BPC category

| Horizon | Best naive baseline | Best original model | Best extra model | Beat the baseline |
|---|---|---|---|---|
| 1 month | 0.406 (series mean) | 0.402 (FT-Transformer) | **0.358 (TabPFN-3.5)** | 5 of 11 |
| 2 months | 0.405 (series mean) | 0.411 (FT-Transformer) | **0.366 (TabPFN-3.5)** | 4 of 11 |
| 3 months | 0.392 (series mean) | 0.430 (XGBoost) | **0.372 (TabPFN-4)** | 3 of 11 |

### BPC leaf

| Horizon | Best naive baseline | Best original model | Best extra model | Beat the baseline |
|---|---|---|---|---|
| 1 month | 0.302 (series mean) | 0.297 (FT-Transformer) | **0.284 (TabPFN-4)** | 5 of 11 |
| 2 months | 0.300 (series mean) | 0.312 (FT-Transformer) | **0.284 (CatBoost)** | 5 of 11 |
| 3 months | 0.295 (series mean) | 0.322 (FT-Transformer) | **0.292 (CatBoost)** | 1 of 11 |

### KET article

| Horizon | Best naive baseline | Best original model | Best extra model | Beat the baseline |
|---|---|---|---|---|
| 1 month | 0.485 (persistence) | 0.519 (XGBoost) | **0.460 (TabPFN-4)** | 2 of 11 |
| 3 months | **0.595 (persistence)** | 0.659 (XGBoost) | 0.637 (TabPFN-3.5) | 0 of 11 |
| 6 months | 0.740 (persistence) | 0.789 (XGBoost) | **0.682 (TabPFN-3.5)** | 1 of 11 |
| 12 months | 0.837 (series mean) | 0.835 (FT-Transformer) | **0.723 (TabPFN-3.5)** | 6 of 11 |

### KET part

| Horizon | Best naive baseline | Best original model | Best extra model | Beat the baseline |
|---|---|---|---|---|
| 1 month | 0.594 (persistence) | 0.601 (XGBoost) | **0.589 (TabPFN-4)** | 2 of 11 |
| 3 months | **0.842 (persistence)** | 0.998 (XGBoost) | 0.845 (TabPFN-3.5) | 0 of 11 |
| 6 months | 1.242 (persistence) | 1.123 (XGBoost) | **1.052 (CatBoost)** | 5 of 11 |
| 12 months | 1.693 (persistence) | 1.419 (XGBoost) | **1.264 (TabPFN-4)** | 7 of 11 |

### NVSC

| Horizon | Best naive baseline | Best original model | Best extra model | Beat the baseline |
|---|---|---|---|---|
| 1 month | 0.365 (persistence) | **0.324 (XGBoost)** | 0.332 (TabPFN-4) | 7 of 11 |
| 3 months | 0.430 (persistence) | **0.365 (XGBoost)** | 0.379 (TabPFN-4) | 10 of 11 |
| 6 months | 0.483 (persistence) | **0.392 (XGBoost)** | 0.410 (TabPFN-4) | 11 of 11 |
| 12 months | 0.491 (persistence) | **0.425 (XGBoost)** | 0.449 (MLP-PLR) | 10 of 10 |

### NOTAM (ROC AUC, higher is better)

| Horizon | Best naive baseline | Best original model | Best extra model | Beat the baseline |
|---|---|---|---|---|
| 1 day | 0.844 (yesterday) | **0.943 (XGBoost)** | 0.942 (TabPFN-4) | 11 of 11 |
| 3 days | 0.750 (yesterday) | **0.918 (XGBoost)** | 0.912 (TabPFN-4) | 11 of 11 |
| 7 days | 0.807 (yesterday) | **0.907 (XGBoost)** | 0.899 (TabPFN-4) | 11 of 11 |

## Caveats

- **TabPFN context caps.** TabPFN uses its training rows as context, so each version sees a
  different amount of history. TabPFN-2.5 is capped at 50,000 rows: 5 of 14 months on BPC leaf, 8
  of 150 on NVSC. TabPFN-3.5 sees the full history except on NVSC, where it is capped at 120,000
  rows (the last 20 of 150 months) to fit a 24 GB GPU. TabPFN-4 always sees the full history.
  The weak TabPFN-2.5 results on BPC leaf and the weak TabPFN results on NVSC coincide with these
  caps. One TabPFN-4 run on NVSC with the full history (RMSLE 0.332, against 0.412–0.415 for the
  capped local versions) supports this.
- **NVSC TabPFN-4 has one run per horizon** (seed 0, not in the 5-seed table): horizons 1, 3 and 6
  (RMSLE 0.332, 0.379, 0.410). A full-history NVSC fit uses well over 1.5M API tokens, against a
  limit of 5M a day (reset at 00:00 UTC), so only two fit in a day; horizon 12 and seeds 1–4 are
  still to run. At 12 months the table counts 10 models.
- **TabPFN-4 is a hosted model** (Prior Labs API, `tabpfn-client` 0.11.6, run on 2026-12-20; the
  public panel rows were uploaded). The hosted model can change, so later runs may differ. The
  local versions use `tabpfn` 10.5.0 with the gated 2.5 and 3.5 weights.
- **Horizon results are single-seed.** Only horizon 1 has 5 seeds. Some gaps in the horizon tables
  are smaller than the seed spread of the 5-seed table, for example on BPC leaf at 2–3 months.
- **Unstable runs.** TabM varies strongly over seeds on KET article (0.50 to 1.15); Regularized MLP
  on KET article and TabNet on BPC show similar spread.
- **BPC is small** (14 training months, 3 test months), so treat its rankings as exploratory.
- **Where they ran.** NVSC TabM, MLP-PLR, TabPFN-2.5 and TabPFN-3.5, and BPC TabPFN-3.5, ran on a
  rented 2× RTX 4090 (Vast.ai); everything else ran locally on an RTX 2070 SUPER. Logs are in
  `logs/vast/` and `logs/`.
