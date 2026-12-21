"""CatBoost for the four panels (shared by every <dataset>_forecast.fit_catboost).

Package defaults, no tuning: 1000 iterations, learning rate chosen automatically by
CatBoost, depth 6. Numeric features go in as floats and the integer ID columns are
declared through `cat_features`, so CatBoost applies its ordered target statistics to them (these use random
permutations because has_time is not set, a package default kept per the no-tuning rule).
RMSE on log1p(count) for the count panels, Logloss for NOTAM's binary `active`.
No early stopping, so no validation split is needed. Seed = offset_seed(42); threads pinned
to XGB_N_JOBS. catboost is imported lazily (optional `extra-models` extra).
"""

import numpy as np
import pandas as pd

if __package__:
    from .seeding import XGB_N_JOBS, offset_seed
else:
    from seeding import XGB_N_JOBS, offset_seed


def _frame(df, num_cols, cat_cols):
    out = pd.DataFrame(df.select(num_cols).to_numpy().astype(float), columns=num_cols)
    for col in cat_cols:
        out[col] = df[col].to_numpy().astype(np.int64)
    return out


def fit_catboost_model(train, test, num_cols, cat_cols, target, classification=False, iterations=None):
    """Fit on `train`, return (prediction on `test`, fitted model).

    Regression predicts log1p(target) and returns counts (expm1, clipped at 0);
    classification returns P(target == 1). `iterations` None keeps the CatBoost default
    (1000); tests pass a small value for speed."""
    from catboost import CatBoostClassifier, CatBoostRegressor

    options = dict(random_seed=offset_seed(42), thread_count=XGB_N_JOBS, verbose=False,
                   allow_writing_files=False, cat_features=list(cat_cols))
    if iterations is not None:
        options["iterations"] = iterations
    x_train = _frame(train, num_cols, cat_cols)
    x_test = _frame(test, num_cols, cat_cols)
    y_train = train[target].to_numpy()
    if classification:
        model = CatBoostClassifier(loss_function="Logloss", **options)
        model.fit(x_train, y_train.astype(int))
        return model.predict_proba(x_test)[:, 1], model
    model = CatBoostRegressor(loss_function="RMSE", **options)
    model.fit(x_train, np.log1p(y_train.astype(float)))
    return np.clip(np.expm1(model.predict(x_test)), 0, None), model
