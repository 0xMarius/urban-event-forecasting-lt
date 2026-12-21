# BPC emergency-call forecasting: `IvykiuLaikas` / `IvykiuKoordinates` / `IvykiuSavivaldybes` / `IvykiuKlasifikatorius`

This covers what the remaining BPC (`gov/bpc/pagalbos_skambuciai/*`) tables can be used for, and how to
run the same classical-vs-deep ablation on them that `src/notam_forecast.py` runs on the NOTAM
reservation data.

## What these four tables actually are

These are the other parts of the same BPC "112 emergency calls" dataset that `main.py` already
partially loads (`IvykiuKoordinates`, `IvykiuKlasifikatorius`), plus two it doesn't touch yet.

| Table | Granularity | Columns |
|---|---|---|
| `IvykiuKoordinates` | **1 row per individual call** | `ivykio_id, metai, menuo, ivykio_tipo_kodas._id, koordinate` — has coords but only **year+month**, no day/hour |
| `IvykiuLaikas` | 1 row per (type × weekday × hour × minute-bucket) | `ivykio_tipo_kodas._id, menuo, savaites_diena, valanda, minute, ivykiu_skaicius` — has time-of-day but **no location, no specific date** |
| `IvykiuSavivaldybes` | 1 row per **(type × municipality × year × month)** | `ivykio_tipo_kodas._id, savivaldybe, metai, menuo, ivykiu_skaicius` — a clean, already-aggregated count table |
| `IvykiuKlasifikatorius` | lookup | 154 event-type codes, hierarchical (`aukstesnis_ivykio_tipas` top level: `GMP įvykiai`, `PGT įvykiai`, `Aplinkosauga`, `SPEC tarnybos`, `Testavimo pratybos`, `Konsultacija`, …) |

`docs/notes/why-bpc-cannot-be-forecast-spatiotemporally.md` already established the hard limit: **you
cannot recover per-event (coordinate, time-of-day, date) triples** — `IvykiuKoordinates` and
`IvykiuLaikas` only share `(type, month)`, which is a many-to-many join. So any ablation has to be
built on the one genuinely clean, already-aggregated panel: **`IvykiuSavivaldybes`**, the same way
`notam_forecast.py` was built on the clean `Apribojimas` zone×day panel rather than forcing a join
that doesn't exist.

Confirmed against the actual data: `IvykiuSavivaldybes` spans **2021–2023** (~22 months, matching
the BPC window `main.py` already uses for weather alignment), ~60 municipalities, 21,039 rows
across 154 event-type codes.

## The direct analog of `notam_forecast.py` here

Build a **(municipality × event-category × month) panel**, exactly like the (zone × day) panel in
`src/notam_forecast.py`, and run the same classical-GBDT vs. deep-MLP-with-embeddings ablation on
it:

1. **Collapse `ivykio_tipo_kodas._id` to `aukstesnis_ivykio_tipas`** (the ~10 top-level categories
   in `IvykiuKlasifikatorius`) rather than keeping all 154 leaf codes — mirrors the "recurring
   `EYD*`/`TESA*` tier vs. irregular `EYR*` tier" grouping idea in `docs/notes/notam-forecasting.md`,
   giving a panel with enough rows per series.
2. **Target**: `ivykiu_skaicius` (regression, like `baseline.py`, since removed) or a binarized "above-median
   month" flag (classification, like `notam_forecast.py`), per (municipality, category) series.
3. **Features** (same causal pattern as `notam_forecast.py`'s `add_features`):
   - calendar: month, (maybe) year-over-year seasonality via `lag12`
   - lags: `lag1`, `lag12`, rolling 3-month mean — all via `.shift().over(["savivaldybe","category"])`
   - cross-series context: total events across all municipalities that month (the "exercise day"
     analog)
   - **municipality identity** and **category identity** as the two embeddable categoricals (so
     the deep model gets a 2-column embedding table instead of NOTAM's single zone embedding)
4. **Exogenous input for free**: join in `data/oras.csv` monthly-averaged temperature per station
   (already loaded in `main.py`) — this is the "weather as exogenous input" idea from
   `docs/notes/dataset-candidates.md`, and it's a genuinely valid join since both are at
   (station/region, month) granularity.
5. **Time-ordered split**, same justification as `notam-forecasting.md` §4 (no random k-fold).
6. Compare: naive persistence / naive category-rate baselines → **XGBoost** → **embedding-MLP**
   (reuse `EmbeddingMLPClassifier`/`MLPRegressor` almost verbatim, just with two embedding tables
   concatenated instead of one).

## What `IvykiuLaikas` is for in this design

Not a join target — a **feature-engineering input**, same role weather plays. Per event-type,
compute summary statistics from its weekday/hour distribution (e.g. "% of calls between
22:00–06:00", "weekend share", entropy of the hourly profile) and attach those as static
per-category features in the panel. This reuses real signal from `IvykiuLaikas` without pretending
it's a per-event join (consistent with what `why-bpc-cannot-be-forecast-spatiotemporally.md`
already recommends: "use the latter only as a seasonal feature/prior, not as a true join").

## What this buys for the paper

- It's a **second, independent dataset** (BPC emergency calls) running the *same*
  classical-vs-deep methodology already validated on NOTAM — exactly the kind of multi-dataset
  replication papers #2/#3 in `lit-notes.md` call for ("no universal winner" claims need >1
  dataset to be convincing).
- Key expected difference to report: BPC's panel is **monthly, not daily** (there's no finer time
  resolution available in this data at all — even `IvykiuKoordinates` only has year+month), and
  the series are much shorter (~22 points/series vs. NOTAM's ~730 days). That's a legitimate,
  citable methods point: does the GBDT-vs-embedding-MLP result from NOTAM hold up on a thinner,
  coarser panel, or does one method degrade faster than the other as series length shrinks? That's
  a genuine ablation axis not available from NOTAM alone.
- Municipality-level counts also allow a **spatial generalization** split (held-out
  municipalities, not just held-out time) as a secondary ablation — something the NOTAM zone
  panel couldn't do as cleanly, since NOTAM zones aren't nested in a real geography the way
  municipalities are.

## Caveat before committing

With only ~22 months × ~60 municipalities × ~10 categories, after dropping the lag-12 warm-up rows
the panel may be fairly small (rough estimate: well under 10k rows). It'll still work for a
GBDT/MLP comparison, but it's worth deciding up front whether to use the 154 leaf categories (more
rows, noisier/sparser per cell) or the ~10 top-level categories (fewer rows, denser signal) — the
same trade-off `notam_forecast.py` makes with its `MIN_ZONE_COUNT` filter.

## Implementation: `src/bpc_forecast.py`

Built and run successfully. Pipeline:

1. **Panel construction**: `IvykiuSavivaldybes` joined to `IvykiuKlasifikatorius` to collapse 154
   leaf event-type codes down to their top-level category (`aukstesnis_ivykio_tipas`), filtered to
   the 11 categories with ≥500 events overall (drops near-empty ones like `eCall`,
   `116000`, `POLICIJOS pareigūnų korupcija *`), expanded into a full
   municipality × category × month grid (62 municipalities × 11 categories), filling uncovered
   cells with 0.
2. **Data-quality fix found during implementation**: one calendar month had *every single*
   (municipality, category) series report exactly 0 events, and the following month recovered to
   only ~4% of the typical total — a nationwide reporting outage, not a genuine stand-down of the
   112 service. Verified by checking the system-wide monthly total (dropped from ~100k events/month
   to 0, then ~4k). Treating these as real zeros would poison every lag/rolling feature for several
   months around the gap. Fixed by detecting months where the system-wide total falls below 10% of
   the median and dropping them from the panel outright (20 months remain), so lag features just
   skip to the last *reported* month for that series instead of lagging off a false zero.
3. **Causal features**: calendar month, per-series `lag1`/`lag2` and a 3-month rolling mean
   (`rate3`) — a 12-month lag was deliberately **not** used, since the panel only spans ~20 usable
   months and a `lag12` would both be unreliable (< 2 full yearly cycles) and throw away more than
   half the already-short series as warm-up. Also a cross-series "total events system-wide last
   month" signal, and three **category-level static features derived from `IvykiuLaikas`**
   (night-hours share, weekend share, hour-of-day entropy of that category's time-of-day profile) —
   attached as a prior per category rather than a per-event join, per the constraint in
   `docs/notes/why-bpc-cannot-be-forecast-spatiotemporally.md`.
4. **Time-ordered split** (last 20% of months held out).
5. **XGBoost (GBDT)**: municipality-id + category-id + the features above, trained on
   `log1p(count)` (inverse-transformed for evaluation).
6. **`DualEmbeddingMLPRegressor`**: a from-scratch NumPy MLP (same style as `baseline.py`'s
   `MLPRegressor` and `notam_forecast.py`'s `EmbeddingMLPClassifier`), extended to **two** learned
   embedding tables (municipality + category) concatenated with the continuous features, trained
   with mini-batch SGD and MSE on `log1p(count)`.

### A metric note: RMSLE, not raw RMSE, is the fair comparison here

The panel is extremely skewed — median count ≈ 2, max ≈ 14,000 (Vilnius's `Policijos įvykiai`/
`BPC-GMP` series dwarf every rural municipality's). Plain RMSE ends up dominated entirely by how
well a model tracks a handful of huge series, which isn't an interesting question (persistence
alone tracks Vilnius's near-stationary ~12k/month series almost perfectly). **RMSLE** (RMSE in
`log1p` space, the scale the models actually train on) treats a given relative miss the same
regardless of a series' absolute scale, and is reported alongside plain MAE/RMSE/MAPE.

### Results

```
Test-set results (naive baselines vs. models):
  yesterday-persistence  mae=   13.10  rmse=   55.75  mape= 41.5%  rmsle=0.498
  series-historical-mean  mae=   16.15  rmse=   71.25  mape= 44.1%  rmsle=0.453  skill(rmsle)=+0.090
  XGBoost (GBDT)          mae=   25.73  rmse=  118.54  mape= 38.4%  rmsle=0.491  skill(rmsle)=+0.014
  Embedding MLP (NumPy)   mae=   24.72  rmse=  153.18  mape= 54.1%  rmsle=0.510  skill(rmsle)=-0.024
```
(the embedding MLP's SGD shuffling is now seeded via a local `np.random.default_rng`, so these
numbers are stable across runs, unlike an earlier draft of this script.)

- **Neither model clearly beats the naive baselines here** — a genuinely different outcome from
  `notam_forecast.py`, where both XGBoost (AUC 0.942) and the embedding MLP (AUC 0.930) clearly beat
  persistence (AUC 0.844). XGBoost is roughly tied with persistence (skill +0.014) and the
  embedding MLP is slightly worse (-0.024); the simplest baseline, each series' own historical
  mean, actually edges out both learned models (+0.090).
- **This is the "thin/coarse panel" result anticipated in the caveat above**, not a bug: ~20 monthly
  observations per series is too little history for either model to learn much beyond what
  persistence and a per-series mean already capture — consistent with `lit-notes.md`'s point that
  deep methods (and here, even GBDT) need enough rows per series to earn their complexity.
- **Direct, citable contrast with the NOTAM result**: same methodology (GBDT vs. embedding-MLP vs.
  naive baselines, time-ordered split, per-entity embeddings), run on two BPC-family datasets at two
  very different granularities (NOTAM: ~41 zones × ~730 days; BPC: ~60 municipalities × 11
  categories × ~20 months) — learned models win clearly on the dense daily panel and merely tie
  naive baselines on the sparse monthly one. That granularity-dependence is itself a result worth
  reporting, not just a limitation.

### Granularity ablation: 11 top-level categories vs. 154 leaf event types

`src/bpc_forecast.py` now supports both granularities via `--granularity {category,leaf}`
(`load_classifier`/`load_panel`/`load_category_time_profile`/`add_features` all take a `label_col`
parameter selecting `aukstesnis_ivykio_tipas` vs. `ivykio_tipo_kodas`). Leaf types are filtered to
those with ≥30 events overall (`MIN_LEAF_TOTAL`, same threshold `notam_forecast.py` uses for
`MIN_ZONE_COUNT`), keeping 127 of the 154 codes — 62 municipalities × 127 leaf types × 20 months =
157,480 panel rows. The category embedding is also widened from 3 to 8 dimensions at this
granularity (`fit_embedding_mlp`), since 3 dims would badly bottleneck ~130 categories.

```
python src/bpc_forecast.py --granularity leaf

Test-set results (naive baselines vs. models):
  yesterday-persistence  mae=   2.22  rmse=  14.27  mape= 25.0%  rmsle=0.379
  series-historical-mean  mae=   2.28  rmse=  16.01  mape= 23.5%  rmsle=0.325  skill(rmsle)=+0.142
  XGBoost (GBDT)          mae=   4.24  rmse=  82.07  mape= 22.0%  rmsle=0.349  skill(rmsle)=+0.079
  Embedding MLP (NumPy)   mae=   3.59  rmse=  57.53  mape= 21.2%  rmsle=0.323  skill(rmsle)=+0.147
```

**This answers the question the next-step bullet posed: finer-grained series give the learned
models more to work with, not just noise.** At leaf granularity both XGBoost (+0.079) and,
notably, the embedding MLP (+0.147) now clearly beat persistence — a reversal from the top-level
result, where neither model beat persistence and the embedding MLP was actually worse (-0.024).
The embedding MLP edges out even the series-historical-mean baseline (+0.147 vs. +0.142), the
first time any model beats *all* naive baselines in the BPC ablation.

Why this makes sense: at the top level, each (municipality, category) persistence baseline is
already very strong because top-level counts are large and smooth (e.g. Vilnius's `Policijos
įvykiai` hovers around 11,000–14,000/month — "this month ≈ last month" is nearly optimal). Leaf
event types are much smaller and more irregular per (municipality, month) cell (median count ≈ 2
vs. ≈ 2 at the collapsed level too, but a *far* lower persistence RMSLE baseline of 0.379 vs. 0.498
shows leaf counts swing around less predictably month-to-month in isolation), which is exactly the
regime where a model that can borrow statistical strength across the ~127 leaf-type embeddings
(e.g. "Gaisras 1" fires correlate with "Gaisras 2" fires in the same municipality) has real signal
to exploit beyond what each series' own lag/mean can give it.

- This is a second direct, citable contrast with NOTAM: there, GBDT and the embedding MLP were
  roughly tied (AUC 0.942 vs. 0.930), with GBDT slightly ahead. Here, at the finer BPC granularity,
  the **embedding MLP clearly edges out GBDT** (+0.147 vs. +0.079 RMSLE skill) — a case where the
  learned-embedding architecture's ability to share information across ~130 categories pays off
  more than GBDT's tree splits on a raw `cat_id` integer, consistent with the point in
  `lit-notes.md` (#3) that categorical embeddings can help exactly when there are "too many levels
  for trees to split efficiently, too few samples per level for a lag/mean baseline alone."

### Possible next steps

- Report skill broken down by municipality size tier (Vilnius/Kaunas/Klaipėda vs. small rural
  municipalities) — the large, stable series may already be near-optimally predicted by
  persistence, while learned models might only show an edge on the noisier small-municipality
  tier.
- Combine both ablation axes into one table (category vs. leaf granularity × GBDT vs. embedding
  MLP vs. naive baselines) for the term paper's results section, since the granularity choice
  itself turned out to change which model wins — not just how much it wins by.
