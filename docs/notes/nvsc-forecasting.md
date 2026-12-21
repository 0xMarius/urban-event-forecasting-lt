# NVSC infectious-disease forecasting: `data/NVSC.csv`

This covers what `data/NVSC.csv` (`gov/nvsc/uzkreciamos_ligos/atvejai/Bendrieji` - infectious
disease case reports) can be used for, and how it was turned into the same classical-vs-deep
ablation `src/bpc_forecast.py`, `src/ket_forecast.py` and `src/notam_forecast.py` already run.

## What this table actually is

One row per (registration center, place, diagnosis, report-date) combination, with
`susirgimo_atveju_skaicius` as a genuine **case-count column** (mean ~5, median 2, max 2192 in
a single row) - like BPC's `ivykiu_skaicius`, rows must be summed by this column, not counted,
to get real totals. `susirgimo_pranesimo_arba_mirties_data` is always the 1st of a month
(month-only granularity, like KET's `anr_uzregistruota`), not a real daily date.

- **351,168 rows**, 2009-2026 (pre-2010 is sparse/garbage, including a stray `1843-03-01`).
- **392 distinct `galutine_diagnoze` values**, 62 distinct `miestas` (exactly Lithuania's
  municipality count) - structurally the same (municipality x category x month) shape as BPC's
  panel, just with diagnosis instead of event category, a much longer history (~16 years vs.
  BPC's ~20 months), and a gentler skew (top-2 diagnoses are ~18% of all cases, vs. KET's single
  article at ~46%).
- **Extremely strong, disease-specific seasonality** - verified directly against the real data:

  ```
  Tick-borne encephalitis by month: 12, 4, 5, 50, 222, 492, 725, 722, 727, 718, 214, 45
                                     J   F  M   A    M    J    J    A    S    O    N   D
  Lyme disease by month:           1105,794,648,749,1467,2474,3439,4001,3705,3289,2487,1483
  Rotavirus enteritis by month:    1664,2041,2966,3280,3097,2156,1406,1085, 817, 893, 998,1206
  Salmonella enteritis by month:    565, 517, 586, 743,1030,1299,1467,1663,1328,1109, 771, 527
  ```

  Tick-borne encephalitis is close to zero November-March and almost all cases fall in May-October
  (a near-binary seasonal switch); Lyme follows the same tick season more gradually; rotavirus
  peaks in late winter/spring; salmonella peaks in summer - opposite phase from rotavirus.
- **A real, explainable COVID-era dip, not a data artifact**: stable ~21,000-26,000 cases/year
  2010-2019, dropping to 11,822 (2020) and 8,500 (2021) - less social contact meant genuinely
  fewer reported communicable-disease cases - then recovering to 25,970 (2024)/24,271 (2025).
  Deliberately **not** dropped the way BPC/KET drop reporting-outage months: this is signal, not
  corrupted data.
- **Geography tracks population, not forest/rural exposure** - contrary to an initial guess:
  Lyme disease's top municipalities (Vilnius, Kaunas, Panevėžys) match the overall all-diagnoses
  ranking almost exactly, the same "biggest city wins" skew BPC has. Getting at genuine per-capita
  incidence (rather than this population-confounded raw count) would need a population-by-
  municipality join, not attempted here.

## Panel + features

Same shape as `bpc_forecast.py`'s (municipality x category x month) panel, built directly (no
separate classifier/lookup join needed - `galutine_diagnoze` is already a flat text label):

- Kept 94 of 391 diagnoses (>= 500 reported cases overall), 61 municipalities, 199 months ->
  1,141,066 grid rows, 1,720,881 total cases.
- Two months get dropped by the same "< 10% of typical month" check `bpc_forecast.py`/
  `ket_forecast.py` use - here it only catches genuinely still-incomplete recent months
  (infectious-disease case confirmation/reporting lags real onset by weeks), not the COVID dip
  (which never falls below ~35% of baseline).
- **Causal features**: `month`, per-series `lag1`/`lag2`, a year-over-year `lag12` (justified by
  ~16 years of history, unlike BPC's ~20-month panel which deliberately excludes it), a 3-month
  rolling mean (`rate3`), a cross-series `total_lag1` (system-wide cases last month), and
  **`diag_month_share`**: each diagnosis's own national month-of-year share of cases, estimated
  from the train split only and attached as an explicit seasonal prior - the same role
  `IvykiuLaikas`-derived features play in `bpc_forecast.py`, added specifically because of how
  strong and disease-specific the seasonality above turned out to be.
  - **Caveat hit and fixed during implementation**: computing this as
    `diag_month_total / diag_total` produced silent `NaN`s (not polars nulls, so `fill_null`
    didn't catch them) wherever a diagnosis had zero cases within the train window specifically
    (e.g. one whose cases happen to concentrate in the test period) - a real `0/0`. Fixed by
    clipping the denominator to >= 1 before dividing.
- **Dual embedding**: municipality + diagnosis, via `DualEmbeddingMLPRegressor` (identical
  architecture to `bpc_forecast.py`'s, `diag_embed_dim=8` given ~94 categories, the same
  widening `bpc_forecast.py` applies past ~20 categories).

## Results

```
python src/nvsc_forecast.py

load_panel: 391 distinct diagnoses, keeping 94 (>= 500 reported cases overall)
load_panel: dropping 2 likely-incomplete recent month(s) (< 10% of typical total cases): [24254, 24321]
load_panel: 61 municipalities x 94 diagnoses x 199 months = 1141066 rows, 1720881 total cases
time_split: train 860100 rows (< period 24284), test 212158 rows (>= period 24284)

Test-set results (naive baselines vs. models):
  last-month-persistence   mae=    0.66  rmse=     6.73  mape=  20.9%  rmsle=0.365
  same-month-last-year     mae=    1.13  rmse=    12.60  mape=  34.9%  rmsle=0.491  skill(rmsle)=-0.345
  series-historical-mean   mae=    1.77  rmse=    18.63  mape=  70.5%  rmsle=0.625  skill(rmsle)=-0.714
  XGBoost (GBDT)           mae=    0.73  rmse=     9.74  mape=  18.1%  rmsle=0.324  skill(rmsle)=+0.111
  Embedding MLP (NumPy)    mae=    0.77  rmse=     9.92  mape=  17.4%  rmsle=0.344  skill(rmsle)=+0.057
```

- **Both models clearly beat every naive baseline, and GBDT edges out the embedding MLP**
  (+0.111 vs. +0.057) - a genuine answer to the question raised while picking this dataset:
  would the "many related categories let an embedding borrow statistical strength" effect that
  made BPC's leaf-level MLP win (+0.147 vs. GBDT's +0.079) replicate here, given 94 diagnoses is
  a similar order of magnitude to BPC's 127 leaf types? **It didn't** - this panel's result looks
  more like `notam_forecast.py`'s zone-activation task (GBDT 0.942 vs. MLP 0.930, GBDT slightly
  ahead) than BPC-leaf's. Plausible reason: here the dominant signal is `month` x `diag_id`
  (strong, disease-specific seasonality), and a GBDT can already split cleanly on that
  interaction with 94 categories x 12 months - a tractable regime for trees, unlike BPC-leaf's
  "127 categories, too few samples per level alone" regime that specifically favored embeddings.
  The near-duplicate-diagnosis structure hypothesized as a reason an embedding *might* win here
  (e.g. `Vėjaraupiai` vs. `Vėjaraupiai be komplikacijų`) evidently wasn't enough to flip the
  result in the MLP's favor.
- **`same-month-last-year` is a worse baseline than plain `last-month-persistence`**
  (skill -0.345), despite how seasonal these diagnoses are - the opposite of what the seasonality
  finding above might suggest. At this fine a grain (municipality x diagnosis x month), most
  cells are zero or near-zero (sparse), and short-range month-to-month continuity within a local
  outbreak cluster evidently matters more than year-over-year seasonal recurrence at the level of
  an individual (municipality, diagnosis) cell.
- **`series-historical-mean` is the worst baseline here** (skill -0.714) - the opposite of
  `bpc-forecasting.md`'s result, where the per-series historical mean was the *best* baseline.
  Consistent with the sparsity point above: a flat per-series average is a poor fit for series
  that are mostly zero punctuated by sharp seasonal spikes, whereas BPC's larger, smoother
  municipality-category series were well-approximated by their own mean.

## What this buys for the paper

- A **fourth independent dataset** at yet another point on the "series density/structure" axis
  this project's other three datasets already map out: NOTAM (dense daily, GBDT~MLP),
  BPC-category (sparse monthly, neither beats persistence), BPC-leaf (same panel, more
  categories, MLP wins clearly), KET (long monthly with strong trend, GBDT ties/MLP fails). NVSC
  adds: long monthly history, strong disease-specific seasonality instead of a secular trend,
  many categories (94) - and here GBDT wins, directly complicating a too-simple "more categories
  always favors the embedding MLP" takeaway from BPC alone.
- A legitimate real-world "this dip is a known external shock, not a data defect" case distinct
  from BPC's reporting-outage and KET's partial-scrape-month data-quality fixes - the 2020-2021
  COVID dip is deliberately kept in the training/test data rather than patched over.
