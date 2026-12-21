---
title: Forecasting urban events in Lithuania's regions
subtitle: "Term paper. Supervisor: Monika Briedienė"
author: Marius Marmakas
date: Vytautas Magnus University, Faculty of Informatics, Kaunas, 2026
---

<!-- Build: bash docs/slides/build_pptx.sh  (slide 1 = title slide from the metadata above; slides 2-39 = the # headings below) -->

# Research object, aim and tasks

**Object:** deep learning methods for forecasting time series of urban events built from Lithuanian open government data

**Aim:** identify deep learning methods for forecasting urban events in Lithuania's territory using open government data (experimental project "Spinta")

1. Analyse the literature on deep learning methods for tabular data
2. Carry out experiments with deep learning methods:
   a. retrieve a subset of datasets relevant in today's context of Lithuania
   b. generate time series from them through preprocessing
   c. generate forecasts using deep learning methods (with baselines and GBDTs for comparison; with and without weather features)
   d. find the optimal methods based on forecast accuracy measures
3. Create visualisations of the time series and resulting forecasts
4. Write a report: research problem, experiments, conclusions, recommendations

# Motivation

- Public services react to a steady stream of events:
  - 112 emergency calls, road-traffic offences
  - infectious-disease cases, military airspace restrictions
- Events follow weekly and seasonal patterns and depend on weather, holidays and special events
- Forecasts allow planning of staffing, patrols and resources instead of only reacting
- Lithuanian open data are published in machine-readable form by the experimental **"Spinta"** platform (get.data.gov.lt) [1]

# Literature: urban event forecasting

- **Context matters**: in New York, adding information about scheduled events reduced taxi-demand forecast error by about 16-21% [2]
- **Simple baselines are hard to beat**: for Tokyo crowds during an earthquake, a typhoon and big events, copying the last observation beat classical statistical models and a simple neural network [3], [4]
- **Sparse data is harder**: forecasting crime in 1 km × 1 km city squares, most squares have no events on most days; with 2 km squares results improved clearly [5]
- Conclusion: aggregate to a suitable regional level and always compare with several naive baselines [2], [3], [5]

# Literature: deep learning for tabular data

- Gradient-boosted trees (XGBoost, LightGBM, CatBoost) remain strong, reliable baselines [6], [7]
- Well-tuned and regularized MLPs are competitive [6], [8]
- FT-Transformer works on a wider range of tasks than other deep models [9]; TabNet is often unstable [6], [10]
- No method wins everywhere: the winner depends on dataset properties [6], [10]
- Most benchmarks use random splits; forecasting needs **time-ordered** splits [7], [11]

# Literature: newer tabular models

- **CatBoost** [21]: boosted trees that encode categories with ordered target statistics
- **MLP-PLR** [22]: an MLP whose numeric inputs first pass through periodic (sin/cos) embeddings
- **TabM** [23]: one MLP holding 32 weight-sharing ensemble members, averaged at prediction time
- **TabPFN** [24]: a Transformer pretrained on synthetic datasets; the training rows are its context, so no training on the target data; strongest on **small tables**
- TabPFN versions: 2.5 [25] up to 50,000 rows, 3.5 [26] up to 1 million, 4 [27] up to 10 million (hosted only)

# Hypotheses

- **H1.** Deep learning methods for tabular data do not consistently outperform gradient-boosted trees on regional event-count panels
- **H2.** Learned models beat naive baselines only when the panel has enough history per series and is close to stationary; on short or strongly trending panels, naive baselines stay competitive
- **H3.** Exogenous weather variables improve forecasts only for plausibly weather-dependent event types, and do not help in general

# Schedule and progress

| Date       | Activity                         | Expected result                                       | Status                                         |
|---------------------|------------------------------|------------------------------------------|---------------------------|
| 2026-09-30 | Results for dataset 1            | Positive score against baseline                       | Done                                           |
| 2026-10-15 | Results for dataset 2            | Positive score against baseline                       | Done                                           |
| 2026-10-31 | Midterm report written           | Problem, methodology, preliminary results             | Done                                           |
| 2026-11    | Midterm defense                  | Progress and preliminary findings defended            | Done                                           |
| 2026-11-30 | Results for dataset 3 or more    | Positive score against baseline                       | 4 done                                         |
| 2026-11-30 | Final report written             | All experiments, conclusions, recommendations         | In progress                                    |
| 2026-12    | Final defense                    | Final results and conclusions defended                | **Next**                                       |

# Datasets

| Name  | Content                                                  | Granularity        | Period                   |
|-------|----------------------------------------------------------|--------------------|--------------------------|
| BPC [12]   | 112 emergency calls per event type and municipality      | month              | 2021-09 - 2023-06        |
| KET [13]   | 7.77 M road-traffic offence citations per legal article  | month, no location | 2017-01 - 2023-12        |
| NVSC [14]  | Infectious-disease cases per municipality and diagnosis  | month              | 2010-01 - 2026-08        |
| NOTAM [15] | Activation of military airspace restriction zones        | day, binary        | 2024-08-12 - 2026-09-27  |
| Weather [16] | Context data: LHMT weather, 52 stations                | aggregated to month | from 2013-04            |
| Air quality [17] | Context data: air-quality stations                 | aggregated to month | mostly 2002-2017        |

# Forecasting questions

| Dataset | Question asked of the data                                                          | Answer type     | Metric  |
|---------------|--------------------------------------------------------------|----------------------|-------------|
| BPC     | How many 112 calls of each event type will each municipality receive next month?  | count           | RMSLE   |
| KET     | How many traffic-offence citations will be issued under each legal article next month (nationwide)? | count | RMSLE |
| NVSC    | How many cases of each disease will each municipality report next month?          | count           | RMSLE   |
| NOTAM   | Will each military airspace zone be reserved tomorrow?                             | yes/no (probability) | ROC AUC |

# Questions across all datasets

- Do deep learning models answer these better than simple baselines and XGBoost? (H1, H2)
- **How far ahead can each question be answered?** (1-12 months, 1-7 days)
- Does adding weather data make the answers better? (H3)

# Train/test split

:::::: columns
::: column
- Chronological split: the last 20% of periods form the test set
- Neural networks with early stopping (TabNet, FT-Transformer, TabM, MLP-PLR) use the last 10% of training periods for validation
- Rolling one-step-ahead forecast: each test period is predicted from the true previous values
:::
::: column
![](../../figures/splits/nvsc_train_test_split.png)
:::
::::::

# Metrics and baselines

- Main metric: **RMSLE**
  - treats a given relative error equally for small and large series
- **Skill** = 1 - RMSLE~model~ / RMSLE~persistence~
- NOTAM (binary): **ROC AUC**
- Baselines (simple rules the models must beat):
  - **Persistence**: next period = last period (last month's count, or yesterday's state for NOTAM)
  - **Series mean**: the average of the series over the training period
  - **Seasonal naive** (NVSC only): the value of the same month one year earlier
  - **Zone rate** (NOTAM only): how often the zone was reserved in the training period

# Models

- **XGBoost** [18]: gradient-boosted trees, histogram method
- **Embedding MLP**: learned embeddings + one hidden layer of 32 ReLU units (NumPy, SGD)
- **Regularized MLP** [8]: same + dropout 0.3 and weight decay 10^-4^
- **TabNet** [19]: hyperparameters chosen on validation periods; log1p lags for NVSC
- **FT-Transformer** [9]: reference implementation, default architecture
- Every model trained **5 times** with different random seeds; tables show the mean (± standard deviation)

# Models: newer additions

- **CatBoost** [21]: package defaults, identifiers as categorical features
- **TabM** [23]: 32 ensemble members, piecewise-linear embeddings
- **MLP-PLR** [22]: periodic embeddings of the numeric features
- **TabPFN-2.5 / 3.5**: local weights; **TabPFN-4**: hosted service (public data uploaded)
- TabPFN context = most recent months that fit: 2.5 sees 5 of 14 on BPC leaf, 8 of 150 on NVSC; 3.5 sees 20 of 150 on NVSC; 4 sees all
- Default settings, same features and split; no tuning

# Panel construction

| Panel | Series                                                  | Periods    | Rows                    |
|-------|---------------------------------------------------------|-----------:|------------------------:|
| BPC   | 62 municipalities × 14 categories (or 148 leaf codes)   | 20 months  | 17,360 (183,520)        |
| KET   | 31 articles (or 87 article parts)                       | 84 months  | 2,604 (7,308)           |
| NVSC  | 61 municipalities × 94 diagnoses                        | 199 months | 1,141,066               |
| NOTAM | 41 zones, binary target                                 | 777 days   | 31,857 (zone reserved on 33% of days) |

# Preprocessing

- **Full grid**: one row per series and period; missing combinations filled with 0
- **Removed**: months below 10% of a normal total (BPC outage Sep-Oct 2022, partial KET Jan 2024, last 2 NVSC months)
- **Kept**: real changes such as the COVID-19 drop (NVSC) and about fourfold growth (KET, likely speed cameras)

# Features, all computed from earlier periods

| Feature group        | BPC                                  | KET                               | NVSC                     | NOTAM                           |
|------------------------|--------------------------|--------------------------|----------------------|----------------------|
| Lags                 | 1, 2 months                          | 1, 12 months                      | 1, 2, 12 months          | 1, 7 days                       |
| Rolling mean         | 3 months                             | 3 months                          | 3 months                 | 7 and 30 days                   |
| Previous period      | national total                       | national total                    | national total           | active zones                    |
| Calendar             | month                                | month                             | month                    | day of week, month, day of year |
| Event-type profile   | night/weekend share, hour entropy | offender age, % women, % foreign | month-of-year share   | -                               |
| Trend                | -                                    | linear trend, year-over-year growth | -                      | -                               |
| Identifiers          | municipality, type                   | article                           | municipality, diagnosis  | zone                            |

::: notes
All features are causal: computed only from periods before the forecast period.
BPC has no 12-month lag: with 20 months, it would discard over half of each series.
KET trend features were added, because the models could not learn the growth from lags alone.
:::


# Results: original models

| Method          | BPC category | BPC subcategory | KET article | KET article part | NVSC      |
|--------------------|----------------:|----------------:|----------------:|----------------:|----------------:|
| Persistence     | 0.449        | 0.353         | **0.485**   | 0.594            | 0.365     |
| Series mean     | 0.406        | 0.302         | 0.855       | 1.998            | 0.625     |
| XGBoost         | 0.435 ± 0.006 | 0.323 ± 0.002 | 0.531 ± 0.015 | **0.591 ± 0.009** | **0.324 ± 0.001** |
| Embedding MLP   | 0.432 ± 0.019 | **0.299 ± 0.003** | 0.765 ± 0.040 | 1.114 ± 0.035 | 0.337 ± 0.004 |
| Regularized MLP | 0.516 ± 0.012 | 0.352 ± 0.001 | 1.138 ± 0.648 | 1.226 ± 0.038 | 0.382 (1 run) |
| TabNet          | 0.712 ± 0.134 | 0.870 ± 0.207 | 0.788 ± 0.070 | 1.295 ± 0.153 | 0.334 ± 0.009 |
| FT-Transformer  | **0.395 ± 0.019** | 0.303 ± 0.010 | 0.808 ± 0.050 | 1.137 ± 0.055 | 0.346 ± 0.002 |

::: notes
Test RMSLE, mean ± standard deviation over 5 seeds; lower is better; best per panel in bold.
Test periods: BPC 3 months, KET 14 months, NVSC 37 months. Seasonal naive (NVSC only): 0.490.
The best original model is within run-to-run variation of a naive baseline on BPC and KET.
:::

# Results: newer models

| Method          | BPC category | BPC subcategory | KET article | KET article part | NVSC      |
|--------------------|----------------:|----------------:|----------------:|----------------:|----------------:|
| Best baseline   | 0.406        | 0.302         | 0.485       | 0.594            | 0.365     |
| Best original   | 0.395        | 0.299         | 0.531       | **0.591**        | **0.324** |
| CatBoost        | 0.415 ± 0.013 | 0.323 ± 0.010 | 0.508 ± 0.011 | 0.598 ± 0.004 | 0.371 ± 0.003 |
| TabM            | 0.470 ± 0.012 | 0.330 ± 0.030 | 0.781 ± 0.301 | 0.784 ± 0.073 | 0.351 ± 0.007 |
| MLP-PLR         | 0.396 ± 0.027 | 0.310 ± 0.016 | 0.788 ± 0.049 | 1.264 ± 0.052 | 0.358 ± 0.005 |
| TabPFN-2.5      | 0.387 ± 0.003 | 0.382 ± 0.007 | 0.541 ± 0.011 | 0.638 ± 0.006 | 0.412 ± 0.003 |
| TabPFN-3.5      | **0.361 ± 0.004** | 0.289 ± 0.001 | 0.469 ± 0.004 | 0.594 ± 0.004 | 0.415 ± 0.001 |
| TabPFN-4        | 0.380 ± 0.007 | **0.284 ± 0.001** | **0.461 ± 0.002** | 0.592 ± 0.003 | 0.332 (1 run) |

::: notes
Mean ± standard deviation over 5 seeds; best value per panel overall in bold.
TabPFN-3.5 and TabPFN-4 beat the best baseline on BPC and KET article in every run.
NVSC TabPFN-4: one run only (API cost), second after XGBoost.
:::

# BPC: 112 emergency calls

- Original models: FT-Transformer (0.395) and Embedding MLP (0.299) best, but within run-to-run variation of the series mean (0.406 / 0.302)
- **TabPFN-3.5** (category 0.361) and **TabPFN-4** (leaf 0.284): best in all 5 runs, 18-20% better than persistence
- TabPFN-2.5 saw only the last 5 of 14 months at leaf level and was worse than persistence (0.382)

# BPC: test error by method

![](../../results_local/seeds/bpc_seeds.png)

# KET: road-traffic offences

- Original models: persistence best at article level (0.485); XGBoost ties at part level (0.591 vs 0.594)
- **TabPFN-4** (0.461) and **TabPFN-3.5** (0.469): the only methods that beat persistence at article level, in every run
- MLP and attention models fail (0.76-1.30): they extrapolate beyond the training range (one MLP predicted about 960,000 citations for a month with 44,311)

# KET: test error by method

![](../../results_local/seeds/ket_seeds.png)

# NVSC: infectious diseases

:::::: columns
::: column
- **XGBoost** best: 0.324, 11% better than persistence
- Local TabPFNs saw only 8 or 20 of 150 months: worse than persistence (0.41)
- **TabPFN-4** with all 150 months: 0.332 (one run), second
:::
::: column
![](../../results_local/seeds/nvsc_seeds.png)
:::
::::::

# NOTAM: airspace restriction zones

:::::: columns
::: column
- ROC AUC, one day ahead: yesterday 0.844, zone rate 0.747
- **XGBoost 0.944**, TabPFN-2.5 0.943, TabPFN-4 0.942, CatBoost 0.941
- Other neural networks 0.928-0.936
- XGBoost best in 3 of 5 runs, TabPFN-2.5 in 2 (by ≤ 0.0003)
:::
::: column
![](../../results_local/seeds/notam_seeds.png)
:::
::::::

# Forecasting further ahead

:::::: columns
::: column
- One model per horizon *h*, trained on data known *h* months earlier
- **NVSC XGBoost** vs persistence: **+11%** at 1 month, **+19%** at 6, **+13%** at 12
- Persistence degrades fastest, so learned models gain with the horizon
- TabPFN-4 (one run): +9% / +12% / +15% at 1 / 3 / 6 months
:::
::: column
![](../../results_local/horizon/nvsc_horizon.png)
:::
::::::

# Forecasting further ahead: other panels

| Panel        | 1 step ahead           | Further ahead                                     |
|-----------|------------------|------------------------------------------------------------|
| NOTAM (AUC)  | XGBoost 0.943 vs 0.844 | 3 days: 0.918 vs 0.750; 7 days: 0.907 vs 0.807 (XGBoost best, TabPFN-4 second) |
| BPC category | TabPFN-3.5 0.358 vs 0.406 | 2 months: TabPFN-3.5 0.366 vs 0.405; 3 months: TabPFN-4 0.372 vs 0.392 |
| BPC leaf     | TabPFN-4 0.284 vs 0.302 | 2 / 3 months: CatBoost 0.284 / 0.292 vs 0.300 / 0.295 |
| KET article  | TabPFN-4 0.460 vs 0.485 | 3 months: persistence best; 6 / 12 months: TabPFN-3.5 0.682 / 0.723 vs 0.740 / 0.837 |
| KET part     | TabPFN-4 0.589 vs 0.594 | 3 months: persistence best; 6 / 12 months: CatBoost 1.052, TabPFN-4 1.264 vs 1.242 / 1.693 |

::: notes
Best learned model vs best naive baseline; one run per horizon.
KET three months ahead: persistence beat every model on both panels.
BPC leaf at 3 months: CatBoost's margin (0.003) is below run-to-run variation.
NOTAM: yesterday's state is weakest 3 days ahead, but recovers at 7 days (weekly exercise pattern).
:::

# Effect of weather features

- Same models, identical rows, with and without monthly temperature, humidity and precipitation (LHMT dataset)
- **NVSC**: small gains (XGBoost 0.331 -> 0.327, Embedding MLP 0.362 -> 0.343)
- **KET**: XGBoost improved (0.530 -> 0.513), but is still worse than persistence
- **BPC**: almost every model got worse (XGBoost category 0.461 -> 0.555)
  - with so few months, extra features let models fit noise

# Correlation analysis

- Raw: tick-borne encephalitis and Lyme disease follow temperature (r ≈ 0.7)
- Deseasonalized: **0 of 1,128** NVSC weather pairs significant (Benjamini-Hochberg [20]): the relation is shared seasonality
- Air quality: 21 NVSC pairs remain significant (PM~10~); associations only

# Correlation analysis: NVSC chart

![](figures/nvsc_correlations.png)

# Hypotheses and limitations

- **H1 supported, with a qualification**: no deep model beat XGBoost everywhere, and every model trained from scratch failed on at least one panel; but pretrained TabPFN-3.5/4 clearly beat XGBoost on the small panels
- **H2 partly supported**: holds for models trained from scratch (clear gains only on NVSC and NOTAM); the pretrained TabPFNs also beat the baselines on the short BPC and trending KET panels
- **H3 partly supported**: weather did not help in general; per-type effects were not measured
- **Limitations**: 3-month BPC test, limited tuning (newer models untuned), monthly data only, single runs for horizons and NVSC TabPFN-4, hosted TabPFN-4 can change

# Results

1. Literature: GBDTs are the default for tabular data; tuned MLPs, TabM and FT-Transformer strongest from scratch; TabNet unreliable; TabPFN best on small tables
2. Experiments:
   a. 4 datasets from "Spinta" (BPC, KET, NVSC, NOTAM) + weather and air quality
   b. 6 panels of monthly or daily time series (2,604 to 1.14 million rows)
   c. weather correlates with counts mostly through seasonality; forecasts by baselines, 2 GBDTs, 6 neural networks, 3 TabPFN versions, with and without weather
   d. optimal: TabPFN-3.5 (BPC category), TabPFN-4 (BPC leaf, KET article), XGBoost (KET part, NVSC, NOTAM); deep learning beat the best baseline on 5 of 6 panels; weather did not help consistently
3. Visualisations: series and splits, forecast errors, correlations with weather and air quality
4. Report written

# Conclusions

- No method is best everywhere; the best one depends on the length and trend of the panel
- Aim achieved: of the deep learning methods, **pretrained TabPFN-3.5/4** suit these data: best on 3 of 6 panels, the only methods that clearly beat the baselines on the short BPC and trending KET article panels
- On long panels (NVSC, NOTAM), **XGBoost** stays best; TabPFN needs the whole history in its context
- Neural networks trained from scratch are unreliable here: they fail under trend (KET), and TabNet varies up to 80% between seeds
- Learned models gain over persistence with the horizon (NVSC: 11% at 1 month, 19% at 6)
- Monthly weather features do not help consistently

# Recommendations and further work

- Long panels: **XGBoost + persistence + series mean** as default; report skill over the best baseline
- Short panels: also try a **pretrained TabPFN**, with the whole history in its context
- Deep models from scratch only on long, near-stationary panels; detrend or bound outputs under trend
- Treat exogenous variables as hypotheses: check deseasonalized correlations first
- Further work: more seeds and statistical tests, more NVSC TabPFN-4 runs, fixed-origin forecasts, population-normalised counts, tuning on time-ordered validation sets

# References (1/4)

[1] Lithuanian open data portal (experimental "Spinta" platform). Available: https://get.data.gov.lt

[2] F. Rodrigues, I. Markou, and F. C. Pereira, "Combining time-series and textual data for taxi demand prediction in event areas: A deep learning approach," *Information Fusion*, vol. 49, pp. 120-129, 2019. doi:10.1016/j.inffus.2018.07.007

[3] R. Jiang et al., "DeepUrbanEvent: A system for predicting citywide crowd dynamics at big events," in *Proc. KDD '19*, 2019, pp. 2114-2122. doi:10.1145/3292500.3330654

[4] R. Jiang et al., "Predicting citywide crowd dynamics at big events: A deep learning system," *ACM TIST*, vol. 13, no. 2, art. 21, 2022. doi:10.1145/3472300

[5] X. Wu, C. Huang, C. Zhang, and N. V. Chawla, "Hierarchically structured transformer networks for fine-grained spatial event forecasting," in *Proc. WWW '20*, 2020, pp. 2320-2330. doi:10.1145/3366423.3380296

[6] H.-J. Ye, S.-Y. Liu, H.-R. Cai, Q.-L. Zhou, and D.-C. Zhan, "A closer look at deep learning methods on tabular datasets," arXiv:2407.00956, 2025.

[7] S. Somvanshi et al., "A survey on tabular data: From tree-based methods to tabular deep learning," *ACM Computing Surveys*, 2026. doi:10.1145/3807777

# References (2/4)

[8] A. Kadra, M. Lindauer, F. Hutter, and J. Grabocka, "Well-tuned simple nets excel on tabular datasets," in *NeurIPS 34*, 2021, pp. 23928-23941.

[9] Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting deep learning models for tabular data," in *NeurIPS 34*, 2021, pp. 18932-18943.

[10] S. B. Rabbani, I. V. Medri, and M. D. Samad, "Attention versus contrastive learning of tabular data - a data-centric benchmarking," arXiv:2401.04266, 2024.

[11] J.-P. Jiang, S.-Y. Liu, H.-R. Cai, Q. Zhou, and H.-J. Ye, "Representation learning for tabular data: A comprehensive survey," arXiv:2504.16109, 2025.

[12] Bendrasis pagalbos centras, "112 pagalbos skambučiai," get.data.gov.lt, tables gov/bpc/pagalbos_skambuciai/IvykiuSavivaldybes, IvykiuKlasifikatorius, IvykiuLaikas. Available: https://get.data.gov.lt/datasets/gov/bpc/pagalbos_skambuciai

[13] Road-traffic offence citations, get.data.gov.lt, table gov/ird/anr/KetPazeidejas. Available: https://get.data.gov.lt/datasets/gov/ird/anr/KetPazeidejas

[14] Nacionalinis visuomenės sveikatos centras, infectious-disease cases, get.data.gov.lt, table gov/nvsc/uzkreciamos_ligos/atvejai/Bendrieji. Available: https://get.data.gov.lt/datasets/gov/nvsc/uzkreciamos_ligos/atvejai/Bendrieji

# References (3/4)

[15] Military airspace zone restrictions, get.data.gov.lt, table gov/on/zonos/Apribojimas. Available: https://get.data.gov.lt/datasets/gov/on/zonos/Apribojimas

[16] Lietuvos hidrometeorologijos tarnyba, automated weather station measurements, get.data.gov.lt, table gov/lhmt/stebejimai/Matavimas. Available: https://get.data.gov.lt/datasets/gov/lhmt/stebejimai/Matavimas

[17] Aplinkos apsaugos agentūra, air-quality station measurements, get.data.gov.lt, table gov/aaa/oro_stociu_matavimai (Averages). Available: https://get.data.gov.lt/datasets/gov/aaa/oro_stociu_matavimai

[18] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. KDD '16*, 2016, pp. 785-794. doi:10.1145/2939672.2939785

[19] S. Ö. Arik and T. Pfister, "TabNet: Attentive interpretable tabular learning," in *Proc. AAAI*, vol. 35, no. 8, 2021, pp. 6679-6687.

[20] Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," *J. R. Stat. Soc. B*, vol. 57, no. 1, pp. 289-300, 1995.

# References (4/4)

[21] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased boosting with categorical features," in *NeurIPS 31*, 2018, pp. 6638-6648.

[22] Y. Gorishniy, I. Rubachev, and A. Babenko, "On embeddings for numerical features in tabular deep learning," in *NeurIPS 35*, 2022. arXiv:2203.05556

[23] Y. Gorishniy, A. Kotelnikov, and A. Babenko, "TabM: Advancing tabular deep learning with parameter-efficient ensembling," in *Proc. ICLR*, 2025. arXiv:2410.24210

[24] N. Hollmann et al., "Accurate predictions on small data with a tabular foundation model," *Nature*, vol. 637, no. 8045, pp. 319-326, 2025. doi:10.1038/s41586-024-08328-6

[25] L. Grinsztajn et al. (Prior Labs Team), "TabPFN-2.5: Advancing the state of the art in tabular foundation models," arXiv:2511.08667, 2025.

[26] B. Jäger et al. (Prior Labs Team), "TabPFN-3.5: Technical report," arXiv:2609.17895, 2026.

[27] Prior Labs, "Introducing TabPFN-4," 1 Dec. 2026. Available: https://priorlabs.ai/blog-posts/tabpfn-4
