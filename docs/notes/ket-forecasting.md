# Traffic-offence forecasting: `KetPazeidejas`

This covers what `data/KetPazeidejas.csv` (`gov/ird/anr/KetPazeidejas`) can be used for, and how it
was turned into the same classical-vs-deep ablation `src/notam_forecast.py` and
`src/bpc_forecast.py` already run on the NOTAM and BPC data.

## What this table actually is

One row per **road-traffic offence citation** ("KET" = *Kelių eismo taisyklės*, road traffic
rules): `anr_uzregistruota` (registration date), `amzius`/`lytis`/`pilietybe` (offender age/sex/
citizenship), `ank_straipsnis`/`ank_straipsnio_dalis` (violated article/part of the administrative
offences code) plus their text labels.

- **7,774,872 rows**, by far the largest raw table in this project (~2.8GB).
- `anr_uzregistruota` is always day-01 of a month → **monthly granularity**, spanning
  **2017-01 to 2024-01 (85 months)**; the last month is a partial scrape (~5k rows vs. a ~70k/month
  median), not a real collapse in citations.
- **No location column at all** (confirmed in `docs/notes/dataset-candidates.md`), unlike
  `Str45Pazeidimas` which has `savivaldybe`/`koordinate`. This rules out anything spatial and any
  join to the BPC/Str45 tables - it's a time-series-only dataset.
- **140 distinct articles**, extremely skewed: `416 str.` (speeding) alone accounts for ~3.6M of
  7.8M rows; `417 str.`/`415 str.` another ~3.1M combined; a long tail of ~100 articles has only a
  handful of citations each.
- Demographic columns have real data-quality issues worth handling explicitly: `amzius` is null in
  ~16% of rows and has a tiny (~0.03%) tail of garbage values (`-2`, `0`, `112`, ...); `lytis`/
  `pilietybe` are null in ~18%.
- **Strong secular growth trend**: annual citations roughly **quadrupled from 2017 (505k) to 2023
  (1.98M)**, almost certainly driven by automated speed-camera rollout (`416 str.` is the dominant
  article). This matters a lot for the modeling choices below - see the extrapolation finding in
  the Results section.

## Why this panel looks like NOTAM's, not BPC's

BPC's `IvykiuSavivaldybes` panel has **two** categorical axes (municipality x category) because it
has both a location and an event-type column. `KetPazeidejas` has no location at all, so there is
only **one** embeddable categorical here - article identity - making the natural panel a plain
`(article x month)` grid, structurally the single-embedding analog of NOTAM's `(zone x day)` panel
rather than BPC's dual-embedding one. The granularity choice BPC makes between its ~11 top-level
categories and ~154 leaf event types has a direct equivalent here too: `ank_straipsnis` alone
(~140 articles) vs. `ank_straipsnis` + `ank_straipsnio_dalis` combined (~450 finer sub-combinations,
e.g. splitting `416 str.` into its separate speeding-band parts).

## Implementation: `src/ket_forecast.py`

Built and run successfully. Pipeline:

1. **Panel construction**: the raw 7.8M-row file is aggregated lazily (`pl.scan_csv` with
   projection pushed down to just the needed columns) straight to `(label, month)` counts rather
   than materialized in full - the 2.8GB file would otherwise be a needless amount of memory to
   hold at once. Labels are either the bare article (`--granularity article`, default) or the
   article+part combination (`--granularity part`), filtered to those with >= 500 citations
   overall, then expanded into a full label x month grid with uncovered cells filled with 0.
2. **Data-quality fix**: the same reporting-outage check `bpc_forecast.py` uses (drop any month
   whose system-wide total falls below 10% of the median) correctly catches and drops the partial
   final month (2024-01, ~5k rows vs. a ~72k median) without needing a special case for "this is a
   partial scrape, not a real outage" - the mechanism generalizes.
3. **Causal features**: calendar month, per-label `lag1` and - unlike `bpc_forecast.py`, which
   deliberately excludes `lag12` because its panel is only ~20 months - a **`lag12`**, since this
   panel spans 84 usable months (comfortably more than a full year), plus a 3-month rolling mean
   (`rate3`) and a cross-series "total citations system-wide last month" signal.
4. **Per-article demographic profile** (from the same file, via a separate lazy aggregation): mean
   offender age (clamped to 14-100 to drop the garbage tail), female share, foreign-citizen share -
   attached as a static per-label prior, the same role `IvykiuLaikas`-derived features play in
   `bpc_forecast.py`.
5. **Time-ordered split** (last 20% of months held out).
6. **XGBoost (GBDT)**: label_id + the features above, trained on `log1p(count)`.
7. **`EmbeddingMLPRegressor`**: a from-scratch NumPy MLP with a **single** learned label embedding
   (NOTAM's single-zone-embedding style, not BPC's dual one), trained with mini-batch SGD and MSE
   on `log1p(count)`.

### Results: article granularity (31 articles >= 500 citations, 84 months)

```
python src/ket_forecast.py

Test-set results (naive baselines vs. models):
  last-month-persistence   mae=  1549.83  rmse=   7090.21  mape=  45.3%  rmsle=0.485
  series-historical-mean   mae=  2807.22  rmse=  10679.63  mape=  83.1%  rmsle=0.855  skill(rmsle)=-0.762
  XGBoost (GBDT)           mae=  1620.19  rmse=   6676.80  mape=  52.9%  rmsle=0.506  skill(rmsle)=-0.043
  Embedding MLP (NumPy)    mae=  5866.89  rmse=  48701.24  mape=  79.5%  rmsle=0.811  skill(rmsle)=-0.673
```

### Results: part granularity (87 article+part labels >= 500 citations, 84 months)

```
python src/ket_forecast.py --granularity part

Test-set results (naive baselines vs. models):
  last-month-persistence   mae=   612.16  rmse=   3069.02  mape=  64.7%  rmsle=0.594
  series-historical-mean   mae=  1067.77  rmse=   4572.13  mape=1698.1%  rmsle=1.998  skill(rmsle)=-2.366
  XGBoost (GBDT)           mae=   604.72  rmse=   2818.67  mape=  61.0%  rmsle=0.572  skill(rmsle)=+0.036
  Embedding MLP (NumPy)    mae=  3211.48  rmse=  26169.85  mape= 459.6%  rmsle=1.425  skill(rmsle)=-1.401
```

### The secular growth trend breaks the naive mean baseline, not just a data-quality quirk

`series-historical-mean` is badly beaten by plain persistence at both granularities (skill -0.762
and -2.366) - the opposite of the BPC result, where the per-series historical mean was the *best*
baseline. The reason is the ~4x 2017-2023 growth trend: a series' whole-train average systematically
underpredicts the held-out period (the most recent, highest-volume months), while "this month ≈
last month" at least tracks the current level of a trending series. This is a legitimate,
citable contrast with `bpc-forecasting.md`'s result: which naive baseline is strongest depends on
whether the underlying series is closer to stationary (BPC) or has a strong secular trend (KET).

### A citable deep-learning failure mode: linear-output extrapolation under trend

The embedding MLP is dramatically worse than both GBDT and persistence at both granularities
(skill -0.673 and -1.401), well beyond what `bpc_forecast.py` saw at its weakest (-0.024). Tracing
the single largest error (predicted ~960,000 citations for `415 str.` against an actual 44,311,
when the highest count ever observed for *any* article in this entire dataset is ~244,000) shows
why: because of the growth trend, several of the test period's `total_lag1`/`lag1` feature values
are **outside the range ever seen during training** (e.g. standardized `total_lag1` reaches 4.73 in
the test set vs. a training max of 3.51). GBDT's tree splits are bounded by leaf values seen during
training and simply saturate at the edge of the training range, but this MLP's output layer is a
plain linear combination of ReLU activations with no final squashing function, so a moderately
out-of-range input can extrapolate to an arbitrarily large output. XGBoost, by contrast, is
essentially unaffected by the same trend (skill -0.043 and +0.036) - a genuine, reportable
architecture-level reason (not just "needs more tuning") to prefer GBDT, or at minimum add explicit
detrending/output-range safeguards to the embedding MLP, on strongly non-stationary panels like this
one, as opposed to the more stationary/cyclical NOTAM and BPC panels already studied.

### Granularity: a smaller, citable version of the BPC leaf-vs-category effect

Same direction as `bpc-forecasting.md`'s category-vs-leaf comparison: XGBoost ties persistence at
the coarse article level (-0.043) and edges past it at the finer part level (+0.036) - finer labels
again give the GBDT a bit more to work with, though the effect is much smaller here than BPC's
leaf-level jump (+0.079), plausibly because KET's dominant trend/scale effects swamp the
category-detail signal that mattered more in BPC's thinner, more stationary panel.

## What this buys for the paper

- A **third independent dataset** running the same methodology, at a third point on the "series
  length/density" axis: NOTAM (~41 zones x ~730 days, dense/daily), BPC (~60 municipalities x 11
  categories x ~20 months, sparse/monthly), KET (~31-87 labels x 84 months, single-axis/monthly but
  much longer history than BPC).
- A genuinely different structural property to contrast against the other two: a strong,
  multi-year secular growth trend rather than BPC/NOTAM's roughly stationary, calendar-driven
  series - which flips which naive baseline is strongest and exposes a concrete extrapolation
  failure mode in the embedding MLP that neither other dataset surfaced.
- Demographic composition (age/gender/citizenship share per article) as a secondary, non-forecasting
  descriptive angle for the paper's motivation/intro, independent of the forecasting ablation.

## Possible next steps

- Add an explicit trend feature (e.g. `period` itself, or a `lag1`-normalized rate) so models don't
  have to infer the secular growth purely from lag features - this would likely help the MLP most,
  given the extrapolation failure traced above. **Done - see
  `docs/notes/ket-forecasting-trend-features.md`.**
- Try clipping or squashing the MLP's output layer (e.g. a soft bound on `log1p(count)` informed by
  the training range) as a direct test of the extrapolation hypothesis, and report before/after.
- Break out `416 str.` (speeding, the dominant and most camera-driven article) from the rest and
  compare its trend/forecastability separately, since it alone may be driving most of the dataset's
  growth and skew.
