"""
Tiny prediction cache: persist per-test-row model predictions to .npz so
downstream artifacts (e.g. nvsc_risk_breakdown.png) can be regenerated without
retraining every model.
==============================================================================
"""

import numpy as np


def save_predictions(path, **arrays):
    """Write named arrays (predictions, labels, metadata columns) to `path`
    as a compressed npz. String columns (e.g. municipality/diagnosis names)
    work too: object-dtype arrays - which is what polars String columns give
    from .to_numpy() - are converted to fixed-width unicode, because np.savez
    would otherwise pickle them and load_predictions refuses pickles."""
    arrays = {name: np.asarray(arr) for name, arr in arrays.items()}
    arrays = {name: arr.astype(str) if arr.dtype == object else arr for name, arr in arrays.items()}
    np.savez_compressed(path, **arrays)


def load_predictions(path):
    """Read an npz written by save_predictions back into a plain dict of
    arrays, keyed by the names they were saved under."""
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}
