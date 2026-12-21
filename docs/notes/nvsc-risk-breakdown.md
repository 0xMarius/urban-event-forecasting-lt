One honest observation from the result, not a bug I introduced: all three models visibly underestimate the actual totals in every panel (black "Actual" bars are consistently the tallest). This is an expected statistical artifact of training on log1p(count) with MSE and transforming back via expm1 — by Jensen's inequality, that systematically underestimates the sum/mean even when the model is well-calibrated in log-space (which is exactly what RMSLE, the metric these models are optimized for, measures). Worth a caveat if you cite this chart: it's good for relative ranking ("which month/place/diagnosis is riskiest") but under-predicts absolute magnitudes.

So we sacrifice accuracy over precision, but for good reason because false positive are more detrimental.

Each colored bar is the sum of that model's predicted case counts over the test period, aggregated the same way as the black "Actual" bar (by calendar month in the left panel, by municipality in the middle, by diagnosis in the right).

Concretely, from build_risk_table() in @C:\Users\Marius\university\term_paper\src\nvsc_forecast.py:

Then each model's bar comes from grouped_bar() doing risk_table.group_by(group_col).agg(pl.col(s).sum()...) for s in ["actual", "xgboost", "embedding_mlp", "regularized_mlp"] — so e.g. the blue "XGBoost" bar for "Vilniaus m. sav." is the sum of XGBoost's predicted count for every (municipality=Vilnius, diagnosis, month) row in the test set.

One nuance worth flagging: these are each model's point predictions for individual (municipality, diagnosis, month) cells, trained to minimize RMSLE (i.e. fit well in log-space), then summed up afterward. They aren't predictions of the aggregate totals directly — which is exactly why (as noted in nvsc-risk-breakdown.md) the sums systematically undershoot the actual sums: summing many individually-unbiased-in-log-space predictions doesn't preserve the right answer in linear space (Jensen's inequality again). So read the colored bars as "what the model would predict for each cell, added up" — useful for seeing relative ranking agreement with reality, not as a calibrated forecast of the total.
