# Lag Features Explained

A "lag feature" is just a **past value of the series used as an input to predict a future value**. Since an MLP has no inherent sense of time order, we manually feed it a sliding window of recent history so it has something to learn from.

## The code

```python
def make_lag_features(series, n_lags):
    n_samples = len(series) - n_lags
    X = np.stack([series[i : i + n_lags] for i in range(n_samples)])
    y = series[n_lags:]
    return X.astype(np.float32), y.astype(np.float32)
```
(`@/c:/Users/Marius/university/term_paper/main.py:56-60`)

With `N_LAGS = 6` (`@/c:/Users/Marius/university/term_paper/main.py:80`), this slides a 6-month window across `monthly_counts` and pairs it with the value immediately following that window.

## Concrete example

Say `monthly_counts = [10, 12, 9, 15, 20, 18, 22, 25]` and `n_lags = 6`:

| Row `i` | `X[i]` (6 lag values)         | `y[i]` (target = next month) |
|---------|-------------------------------|-------------------------------|
| 0       | `[10, 12, 9, 15, 20, 18]`      | `22`                          |
| 1       | `[12, 9, 15, 20, 18, 22]`      | `25`                          |

Each row of `X` is "the last 6 months' counts," and the corresponding `y` is "the count in the 7th month." The model is trained to learn the mapping `f(last_6_months) → next_month`.

## Why this is necessary

- Turns a **sequence problem** into an ordinary **supervised regression problem**: fixed-size vector in, single scalar out — exactly what `nn.Linear(n_in, n_hidden)` expects (`@/c:/Users/Marius/university/term_paper/main.py:71`, where `n_in = N_LAGS = 6`).
- Gives the model access to **trend/momentum information** — e.g. "counts have been rising the last few months" — which a single most-recent value alone wouldn't capture.
- The window size (`n_lags`) is a hyperparameter: too small and the model can't see enough history (misses seasonality); too large and you lose training samples (`n_samples = len(series) - n_lags` shrinks) and risk overfitting with too many input dimensions relative to data size.

## Relation to the naive baseline

The naive persistence baseline (`@/c:/Users/Marius/university/term_paper/main.py:110`) just takes `X_test[:, -1]` — the *last* column of the lag window, i.e., only the most recent month. The MLP baseline is meant to do better by using all 6 lag values instead of just the last one, but as seen in your run, it currently isn't beating that simple slice — likely due to the unnormalized scale issue discussed earlier.


