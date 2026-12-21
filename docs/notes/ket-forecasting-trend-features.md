# Follow-up: explicit trend features for `src/ket_forecast.py`

This follows up on the first "possible next step" in `docs/notes/ket-forecasting.md`: the embedding
MLP's catastrophic extrapolation failure (predicting ~960,000 citations for `415 str.` against an
actual 44,311 - almost 8x the highest count ever observed for *any* article) was traced there to
the panel's strong secular growth trend pushing test-period lag/total features outside the range
ever seen during training, which a plain linear-output MLP extrapolates unboundedly on. This adds
two explicit trend features to `src/ket_forecast.py`'s `FEATURE_COLS` so growth doesn't have to be
inferred purely from raw-magnitude lag features, and measures whether that actually helps.

## What was added

In `add_features()`:

- **`trend`** = `period - period.min()`: a plain linear time index (0, 1, 2, ... for each month in
  the panel), giving every model a direct signal for "how far into the growth trend are we" instead
  of making it infer that purely from how large `lag1`/`total_lag1` happen to be.
- **`yoy_rate`** = `log1p(lag1) - log1p(lag12)`: a scale-invariant year-over-year growth-rate
  feature (this month vs. the same month a year ago, in log space) that stays in a bounded range
  even as the raw counts keep climbing - unlike `total_lag1`, whose magnitude keeps growing right
  along with the trend it's meant to describe.

### A wrong first attempt worth recording: a plain ratio blows up on discontinued articles

The first version of `yoy_rate` was a plain ratio, `lag1 / (lag12 + 1)`. That reintroduced almost
exactly the problem it was meant to fix: several kept labels are legal provisions that were
discontinued or introduced partway through the panel (e.g. `463 str. (iki 2022-08-01)`, literally
"until 2022-08-01"), so their `lag12` genuinely hits 0 in some rows. Dividing by `lag12 + 1 ≈ 1` in
that case just returns `lag1` itself, reintroducing an unbounded-magnitude outlier - confirmed in
the data: `yoy_rate` reached **130** for `463 str. (iki 2022-08-01)` (lag1=130, lag12=0), badly
skewing that feature's own standardization statistics (train-set max after z-scoring was 26.6σ).
Switching to the log-difference form fixes this: `log1p(130) - log1p(0) = 4.88` instead of `130`,
and the feature's overall range across the whole panel is now a sane **-4.9 to +4.9** (mean 0.13,
std 0.87) instead of 0-130.

## Results: before vs. after

"Before" is the baseline from `docs/notes/ket-forecasting.md` (`FEATURE_COLS` without `trend`/`yoy_rate`).
"After" is the same script with both features added (current `src/ket_forecast.py`).

### Article granularity (31 articles >= 500 citations, 84 months)

```
                          rmsle (before)  rmsle (after)  skill (before)  skill (after)
last-month-persistence    0.485           0.485           -               -
series-historical-mean    0.855           0.855          -0.762          -0.762
XGBoost (GBDT)             0.506           0.530          -0.043         -0.094
Embedding MLP (NumPy)      0.811           0.722          -0.673         -0.489
```

### Part granularity (87 article+part labels >= 500 citations, 84 months)

```
                          rmsle (before)  rmsle (after)  skill (before)  skill (after)
last-month-persistence    0.594           0.594           -               -
series-historical-mean    1.998           1.998          -2.366          -2.366
XGBoost (GBDT)             0.572           0.591          +0.036         +0.004
Embedding MLP (NumPy)      1.425           1.155          -1.401         -0.946
```

(Naive baselines are naturally unaffected - they don't use the feature set at all.)

## What this shows

- **The embedding MLP improves substantially at both granularities** (RMSLE 0.811 -> 0.722 at the
  article level, 1.425 -> 1.155 at the part level - skill improves by +0.18 and +0.46
  respectively). Re-running the exact worst-error row from `docs/notes/ket-forecasting.md`
  (`415 str.`, actual=44,311) with the new feature set, its prediction drops from **960,190** down
  to **89,554** - back under the 123,704 ceiling of any count ever observed for any article. The
  *overall* largest test-set overshoot moves to a different row (`416 str.`, actual=73,286), now
  predicting **~295,000** - still about **2.4x** that same ceiling, down from the old worst case's
  **7.8x**. So the extrapolation is clearly less violent almost everywhere, but **not eliminated**:
  the model can still extrapolate past the training range using the other continuous features even
  when the engineered trend features themselves are well-behaved.
- **XGBoost is essentially unaffected** (both changes are within noise, -0.043 -> -0.094 and
  +0.036 -> +0.004) - unsurprising, since a GBDT can already approximate "how far into the trend
  are we" and "recent growth rate" from splits on `period`-correlated features like `lag1`/
  `total_lag1`/`lag12` that it already had; explicit trend features are largely redundant
  information for a tree-based model, not new signal.
- **This confirms the failure traced in `docs/notes/ket-forecasting.md` is at least partly architectural,
  not purely a missing-feature problem**: giving the linear-output MLP better-behaved inputs
  helps a lot, but doesn't fully close the gap to GBDT or even plain persistence. The other
  next-step idea there - clipping/squashing the MLP's output layer to the training range - is still
  worth trying as a complementary fix, since it targets the actual unbounded-output mechanism
  rather than just reducing how far out-of-range the inputs get.

## Takeaway for the term paper

A concrete, reportable methods point: **feature engineering alone materially reduces but does not
fully fix a linear-output network's extrapolation failure under a strong non-stationary trend**,
while a GBDT's bounded leaf predictions make it robust to the same trend with or without the extra
features. That's a cleaner, more specific version of the general "GBDT vs. embedding-MLP, no
universal winner" finding this project's other datasets (NOTAM, BPC) already support - here the
*mechanism* for why one method loses is identifiable and traceable to a specific architectural
property (unbounded linear output vs. bounded tree leaves), not just an aggregate metric gap.
