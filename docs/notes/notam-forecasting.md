Good — I pulled several hundred actual `Apribojimas` rows to characterize this properly. Here's what the restriction-reservation data actually looks like, and why it's a genuinely well-structured forecasting target.

## There's a fixed catalog of recurring zones
Most reservations are for a **small, named set of permanent danger/training areas**, each with a *constant* vertical envelope (so the zone geometry itself isn't the hard part — only *when* it's active is):

| Zone | Typical envelope |
|---|---|
| `EYD9 Pabradė` | GND–20200 MSL |
| `EYD10 Rukla` | GND–6150 MSL |
| `EYD11 Rokai` | GND–6600 MSL |
| `EYD12 Pilviškiai` | GND–15000 MSL |
| `EYD13 Alytus` | GND–6850 MSL |
| `EYD14 Tauragė` | GND–6700 MSL |
| `EYD15 Telšiai` | GND–7000 MSL |
| `EYD16 Klaipėda` | GND–6650 MSL |
| `EYD21 Ignalina 2` | GND–9500 MSL |
| `EYD25 Pajuostis` | GND–3500 MSL |
| `EYD39 Rūdninkai 1` / `EYD43 Rūdninkai 5` | GND–9400 / GND–24000 MSL |
| `TESA*` series (`TESA2B`, `TESA5`, `TESA10A/10B`, `TESA11A`, `TESA12A`, `TESA310A/311A`) | various flight levels (FL 65–320) |

These repeat constantly (Pabradė, Rukla, Rūdninkai are well-known Lithuanian/NATO training grounds). This means the core forecasting task is naturally framed as: **"will zone Z be reserved on day D?"** — a per-zone binary/count time series, not a free-form spatial problem. That's a clean multi-series panel setup (~15-20 series), similar in spirit to the municipality-panel idea discussed earlier but with real daily granularity instead of monthly.

## There's also an irregular, exercise-coded tier
Alongside the fixed zones, there are one-off **NATO-style codenamed** restricted areas — `EYR165 (Sparrow Three)`, `EYR169 (Hawk-Long)`, `EYR34 CUDGEL S`, `EYR200`, `EYR205` — which look like larger multinational exercises rather than routine local training. These don't repeat by name, so they're much harder to forecast directly, but their *frequency* (how often some new named exercise shows up) is itself a time series you could model, and gives you a natural "regular vs. irregular" comparison: do lag-based models do well on the ~15 recurring zones but fail on the irregular exercise tier? That's a good methods point.

## Two structural quirks worth building into the task design
1. **Short, fairly constant lead time.** `create_date` (when the reservation is logged) is almost always ~1 day before the reservation date itself (e.g. created `2025-07-14T10:47`, reserved for `2025-07-15`). So this isn't a long-horizon forecasting problem by construction — you're essentially nowcasting ~1 day ahead, which is a real constraint on what "forecasting" can mean here and should be stated explicitly rather than assumed away.
2. **Cancellations are tracked separately from the booking.** Some rows show `"Cancel"` in `from_d0`/`till_d0` plus a `cancel_d0` timestamp — meaning a non-trivial fraction of *booked* reservations never actually happened. This gives you two distinct targets: forecasting **bookings** (`est_from`/`est_till`) vs. forecasting **actual activation** (`from_d0`/`till_d0`), with the gap between them (a cancellation-rate series) being its own interesting secondary signal — similar to a no-show problem.

## Scale
13,570 `Apribojimas` rows and 3,736 `Pranesimas` (NOTAM) rows over roughly **Oct 2024–Oct 2026** (~2 years) — that's enough density (~18 reservations/day system-wide) for daily multi-series forecasting, though note the NOTAM count is only ~27% of the reservation count, meaning NOTAMs aren't issued 1:1 per reservation (possibly only larger/less routine zones get a public NOTAM) — worth confirming before assuming every `Apribojimas` row has a matching `Pranesimas` row.

## What method to use

Given the short (~1 day) effective forecast horizon, calendar/periodicity-dominated signal, and a modest panel of ~15–41 zones over ~2 years — most of the "memory" being things like day-of-week and days-since-last-booking rather than long sequential dependence — the recommended approach, in order:

### 1. Primary baseline: gradient-boosted trees (XGBoost)
Treat it as **tabular binary classification**: one row per (zone, day), target = "was this zone reserved/active on this day," with features:
- zone identity (categorical)
- calendar: day-of-week, month, day-of-year (captures training schedules/seasonality directly, no need to learn it from raw sequence)
- lags: was this zone active 1/2/7/14 days ago, rolling activity rate over the trailing N days, days-since-last-booking
- cross-zone context: how many zones total were active yesterday (captures exercise days where multiple zones get booked together)

This is the actual first choice, not just a baseline to beat — per `lit-notes.md` (papers #3/#4), GBDT is the standard strong, stable baseline on exactly this kind of heterogeneous tabular/calendar-driven data, and with ~13,570 rows spread across ~15-41 zones there isn't enough data per series for a deep sequence model to earn its complexity.

### 2. The deep-learning comparator: extend the existing MLP-with-lags, add a zone embedding
Rather than reaching for LSTM/TCN/N-BEATS (which want long, dense sequences to show any advantage — and Rodrigues et al. in `lit-notes.md` found LSTM doesn't automatically beat simple lag-window MLPs on this kind of task), the natural "deep" analog is: keep `baseline.py`'s lag-window MLP architecture, but add a **learned embedding for zone identity** concatenated with the lag/calendar features before the hidden layer. This is a direct extension of existing code, and it's the fair deep-learning counterpart to the GBDT model above (same features, same task, just a different function class).

### 3. Why not LSTM/TCN as the main method
- Each zone's series is short (≤730 daily points) and mostly zeros (sparse activation) — not the dense, long-horizon regime where TCN/LSTM typically earn their keep.
- The ~1-day lead time means there's no long sequence to "unroll" anyway — you're not forecasting 30 days out, you're nowcasting tomorrow.
- A single shared TCN over the full zone panel (multi-channel input, one channel per zone) could still be included for breadth, but should be expected to roughly tie the embedding-MLP, not clearly beat it — itself a useful, citable result given paper #3's "no universal winner" finding.

### 4. Validation design
- **Time-ordered split only** (train on earlier dates, test on later), never random k-fold.
- **Report per-regime results separately**: recurring zones (`EYD*`, `TESA*`) vs. the irregular exercise-codenamed tier (`EYR*`).

#### Why not random shuffling for the split
- **It leaks future information into training, inflating the score artificially.** With lag features (`lag1`, `lag7`, `rate7`, `rate30`), a randomly-shuffled training row from, say, March 2026 could sit right next to a test row from January 2026. More importantly, random splits let the model implicitly learn the *specific* booking patterns of the exact same period it's tested on (e.g. if zone X was booked every Tuesday in a 3-week exercise block, random shuffling puts some of those Tuesdays in train and others in test — the model doesn't have to generalize to an unseen *future*, it just memorizes a pattern from a period it's partially already seen).
- **The real deployment scenario is strictly forward-looking.** In practice you'd use this model to predict tomorrow's bookings using only past data — you can never randomly sample from the future when actually deploying it. A random split evaluates a scenario that will never occur in practice and overestimates real-world performance.
- **Called out explicitly in `lit-notes.md`** (papers #3 and #6): standard tabular ML practice assumes i.i.d. rows and uses random k-fold CV, but time series / temporal data violates that assumption. Paper #6 specifically notes "TabReD argues for time-based train/test splits; most methods degrade under temporal shift."
- **It would hide real distribution shift.** Given the ~2-year span likely includes training-schedule changes, new zones, or geopolitically-driven changes in exercise frequency, a time-ordered split is the only way to honestly measure whether the model still works when the *future* looks different from the past — the actual question a forecasting paper needs to answer.

## Implementation: `src/notam_forecast.py`

Built and run successfully. Pipeline:
1. **Panel construction**: restricted to the 41 zones with ≥30 bookings (89% of all reservation rows), expanded into a full zone×day grid over 2024-08-12 to 2026-09-27 (31,857 zone-days, 33% positive), filling non-booked days with 0.
2. **Causal features**: day-of-week/month/day-of-year, per-zone lag-1/lag-7 activity, 7-/30-day rolling activation rate, and a cross-zone "how many zones active yesterday" signal — all computed strictly from the past, via Polars `.shift()`/`.rolling_mean()` grouped `.over("zone_name")`.
3. **Time-ordered split** (last 20% of calendar days held out — no random shuffling, per above).
4. **XGBoost (GBDT)**: zone_id + calendar + lag features, passed as plain numeric features (no pandas/pyarrow categorical dtype needed — a GBDT can still separate zones across many trees/splits even with a nominally ordinal encoding).
5. **`EmbeddingMLPClassifier`**: a from-scratch NumPy MLP (same style as the `MLPRegressor` in `baseline.py`, since removed) with a learned zone-embedding table concatenated with the continuous features, trained with mini-batch SGD and binary cross-entropy, including manual gradient accumulation into the embedding table via `np.add.at`.

### Results

```
Test-set results (naive baselines vs. models):
  always-inactive          acc=0.552  prec=0.000  recall=0.000  f1=0.000  auc=0.500
  yesterday-persistence    acc=0.846  prec=0.828  recall=0.829  f1=0.828  auc=0.844
  zone-historical-rate     acc=0.676  prec=0.711  recall=0.465  f1=0.562  auc=0.747
  XGBoost (GBDT)           acc=0.871  prec=0.855  recall=0.857  f1=0.856  auc=0.942
  Embedding MLP (NumPy)    acc=0.852  prec=0.812  recall=0.869  f1=0.840  auc=0.930
```

- **Naive persistence (yesterday = today) is a genuinely strong baseline here** (AUC 0.844) — confirms the "bookings tend to span multiple consecutive days" pattern expected from multi-day exercises.
- **Both models clearly beat it**: XGBoost reaches AUC 0.942, the embedding MLP close behind at 0.930 — validating that this is a case where GBDT and a modest MLP both work well, and neither needs LSTM/TCN-level complexity to succeed, consistent with what `lit-notes.md` predicted for this kind of short-horizon, calendar-driven tabular task.
- **Zone-historical-rate alone is weak** (AUC 0.747) — static base rates miss the real driver (day-to-day momentum/multi-day bookings), confirming the lag features are doing the real work.

### Possible next step
Report results split by the recurring (`EYD*`/`TESA*`) vs. irregular (`EYR*`-codenamed) tiers separately, to test the "lag-based models do well on recurring zones but struggle on the irregular exercise tier" hypothesis from above.