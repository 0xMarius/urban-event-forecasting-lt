# Weather-comparison metrics: MAE, RMSE, MAPE, RMSLE

Explains the four metrics `report()` prints in `bpc_weather_forecast.py` / `ket_weather_forecast.py` / `nvsc_weather_forecast.py` (and the underlying `<dataset>_forecast.py` scripts), and tabulates the baseline-vs-+weather results from those three scripts' last runs.

## The metrics

### MAE — Mean Absolute Error
```
MAE = mean(|prediction - actual|)
```
Average size of the miss, in the data's own units (raw counts: calls, citations, cases). Treats every unit of error the same regardless of direction. Easy to interpret directly ("the model is off by about 35 calls on average") but doesn't account for how big that miss is relative to the true value — being off by 35 means very different things for a municipality with 10 calls/month vs. one with 10,000.

**Lower is better.**

### RMSE — Root Mean Squared Error
```
RMSE = sqrt(mean((prediction - actual)^2))
```
Also in the data's own units, but squaring the errors before averaging means large misses are penalized disproportionately more than small ones — a single row the model gets very wrong can dominate the whole metric. Useful for flagging "does this model occasionally blow up badly," but on these skewed panels (a handful of huge municipalities/articles/diagnoses next to a long tail of small ones) RMSE ends up dominated by how well a model tracks that handful of huge series specifically, which is why every `<dataset>_forecast.py` script uses RMSLE, not RMSE, as its headline comparison metric.

**Lower is better.**

### MAPE — Mean Absolute Percentage Error
```
MAPE = mean(|actual - prediction| / actual) * 100%
```
Expresses the average miss as a percentage of the true value instead of raw units, so it's comparable across series of very different scale (a rural municipality vs. Vilnius). The scripts clamp the denominator with a floor (`eps=1.0` in `bpc_forecast.py`/`ket_forecast.py`/`nvsc_forecast.py`'s `mape()`) because these are integer counts and many rows are 0 or close to it — without the floor, a tiny true value turns a small absolute miss into a multi-million-percent MAPE on exactly those rows.

**Lower is better.**

### RMSLE — Root Mean Squared Log Error
```
RMSLE = sqrt(mean((log1p(prediction) - log1p(actual))^2))
```
RMSE computed in log-space instead of raw-count space. Because it's computed on `log1p(count)`, a given *proportional* miss (e.g. predicting 150 when the true value is 100, or 1500 when the true value is 1000) contributes the same amount to RMSLE regardless of whether the series is small or huge — unlike plain RMSE, which would weight the second case 100x more heavily. This also matches what every model here is actually trained to minimize (`log1p(count)` with MSE loss, then `expm1()`'d back for the other metrics), so RMSLE is the metric the models are genuinely optimizing for, not an afterthought.

Rule of thumb for reading an RMSLE value: `exp(RMSLE)` is roughly the typical *multiplicative* miss. RMSLE = 0.5 → `exp(0.5) ≈ 1.65`, i.e. predicting ~165 when the truth is 100 (or ~61 when the truth is 100), not a small miss. See each script's `skill_score()` (`1 - rmsle_model / rmsle_baseline`) for how RMSLE is compared against the naive persistence baseline — **positive skill means the model beats the naive baseline**.

**Lower is better.**

## Quick reference

| Metric | Units | Higher or lower is better | Sensitive to outliers / scale? |
|---|---|---|---|
| MAE | raw counts | **Lower** | Least sensitive to outliers; blind to series scale |
| RMSE | raw counts | **Lower** | Most sensitive to outliers; dominated by a few huge series on these skewed panels |
| MAPE | % | **Lower** | Scale-independent; needs an epsilon floor near zero |
| RMSLE | log(counts) | **Lower** | Scale-independent and matches the training objective — the metric these scripts treat as authoritative |
| skill(rmsle) | unitless | **Higher (positive)** | Positive = beats the naive persistence baseline; negative = worse than just guessing "same as last period" |

## Results: baseline vs. baseline + weather features

### BPC (category granularity, test period = ~3 months)

| Model | Config | MAE | RMSE | MAPE | RMSLE |
|---|---|--:|--:|--:|--:|
| *yesterday-persistence* | — | 15.44 | 72.72 | 35.7% | 0.466 |
| XGBoost | baseline | 34.08 | 182.51 | 32.6% | 0.447 |
| XGBoost | + weather | 47.28 | 247.28 | 37.7% | 0.530 |
| Embedding MLP | baseline | 42.88 | 257.07 | 41.3% | 0.482 |
| Embedding MLP | + weather | 45.01 | 166.71 | 59.7% | 0.596 |
| Regularized MLP | baseline | 95.89 | 853.70 | 50.5% | 0.585 |
| Regularized MLP | + weather | 88.94 | 733.01 | 66.3% | 0.686 |

### KET — article granularity

| Model | Config | MAE | RMSE | MAPE | RMSLE |
|---|---|--:|--:|--:|--:|
| *last-month-persistence* | — | 1549.83 | 7090.21 | 45.3% | 0.485 |
| XGBoost | baseline | 1639.82 | 6603.65 | 58.9% | 0.533 |
| XGBoost | + weather | 1698.40 | 6904.73 | 47.2% | 0.502 |
| Embedding MLP | baseline | 2401.78 | 13426.98 | 67.5% | 0.722 |
| Embedding MLP | + weather | 2172.05 | 8923.86 | 72.8% | 0.786 |
| Regularized MLP | baseline | 7451.27 | 51685.05 | 89.0% | 0.774 |
| Regularized MLP | + weather | 4428.77 | 26974.76 | 90.5% | 0.809 |

### KET — part granularity

| Model | Config | MAE | RMSE | MAPE | RMSLE |
|---|---|--:|--:|--:|--:|
| *last-month-persistence* | — | 612.16 | 3069.02 | 64.7% | 0.594 |
| XGBoost | baseline | 654.41 | 2946.61 | 67.3% | 0.588 |
| XGBoost | + weather | 716.27 | 3341.91 | 61.4% | 0.580 |
| Embedding MLP | baseline | 5062.72 | 35717.13 | 228.0% | 1.155 |
| Embedding MLP | + weather | 2424.65 | 23518.73 | 239.7% | 1.156 |
| Regularized MLP | baseline | 1460.87 | 11477.35 | 243.0% | 1.217 |
| Regularized MLP | + weather | 1201.31 | 9335.55 | 266.2% | 1.298 |

### NVSC

| Model | Config | MAE | RMSE | MAPE | RMSLE |
|---|---|--:|--:|--:|--:|
| *last-month-persistence* | — | 0.70 | 7.41 | 21.6% | 0.356 |
| XGBoost | baseline | 0.83 | 11.69 | 19.5% | 0.330 |
| XGBoost | + weather | 0.83 | 11.58 | 19.5% | 0.328 |
| Embedding MLP | baseline | 1.41 | 129.95 | 22.2% | 0.362 |
| Embedding MLP | + weather | 1.54 | 151.31 | 20.9% | 0.343 |
| Regularized MLP | baseline | 1.06 | 14.91 | 23.2% | 0.408 |
| Regularized MLP | + weather | 1.03 | 13.87 | 21.2% | 0.404 |

## Reading these tables together

RMSE often moves in the *opposite* direction from RMSLE/MAPE in these tables (e.g. KET part-level Embedding MLP's RMSE improves with weather while MAE/RMSLE/MAPE are mixed-to-worse; NVSC's Embedding MLP RMSE roughly doubles baseline→weather even though MAPE improves). That's RMSE being dominated by whichever few outlier rows (a huge municipality/article/diagnosis cell) the model happens to miss badly on that particular run, not a reliable signal of whether weather actually helped — which is exactly why RMSLE (not RMSE) is the metric these scripts use for `skill_score()` and for the bar charts.
