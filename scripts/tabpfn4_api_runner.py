# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "tabpfn-client>=0.11.6",
#     "numpy",
#     "pandas",
# ]
# ///
"""TabPFN-4 through the Prior Labs hosted API, in its own environment.

tabpfn-client pins scikit-learn<=1.9.0 while the project needs >=1.9.1, so the client never
enters the project environment: src/tabpfn_model.py writes the context and test matrices to
an .npz file and runs this script with `uv run --script` (uv builds the isolated environment
from the header above). The panels are public open-government data; the rows are uploaded to
Prior Labs' servers.

    uv run --script scripts/tabpfn4_api_runner.py IN.npz OUT.npz

IN.npz holds x_train, y_train, x_test, cat_idxs, task ("regression"/"classification") and
random_state.
OUT.npz receives prediction (mean, or P(class 1)). The API key is read from TABPFN_TOKEN or
the token cached by the tabpfn package (~/.cache/tabpfn/auth_token).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_PATH = "v4_default"  # TabPFN-4


def api_token():
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if token:
        return token
    for path in (Path.home() / ".cache" / "tabpfn" / "auth_token", Path.home() / ".tabpfn" / "token"):
        if path.is_file() and path.read_text().strip():
            return path.read_text().strip()
    raise SystemExit("No Prior Labs API key: set TABPFN_TOKEN or run the TabPFN setup once.")


def frame(x, cat_idxs):
    """DataFrame with the ID columns as pandas categoricals, so the API treats them as categories."""
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    for i in cat_idxs:
        df[f"f{i}"] = df[f"f{i}"].round().astype("int64").astype(str).astype("category")
    return df


def main(in_path, out_path):
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor, set_access_token

    data = np.load(in_path, allow_pickle=False)
    task = str(data["task"])
    cat_idxs = [int(i) for i in data["cat_idxs"]]
    x_train, x_test = data["x_train"], data["x_test"]
    # consistent category sets between context and test rows
    combined = frame(np.vstack([x_train, x_test]), cat_idxs)
    train_df, test_df = combined.iloc[:len(x_train)].reset_index(drop=True), combined.iloc[len(x_train):].reset_index(drop=True)

    set_access_token(api_token())
    random_state = int(data["random_state"]) if "random_state" in data else 0
    if task == "regression":
        model = TabPFNRegressor(model_path=MODEL_PATH, random_state=random_state)
        model.fit(train_df, data["y_train"].astype(np.float64))
        prediction = np.asarray(model.predict(test_df), dtype=np.float64)
    else:
        y = data["y_train"].astype(int)
        model = TabPFNClassifier(model_path=MODEL_PATH, random_state=random_state)
        model.fit(train_df, y)
        proba = np.asarray(model.predict_proba(test_df))
        classes = list(model.classes_)
        prediction = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(test_df))
    np.savez(out_path, prediction=np.asarray(prediction, dtype=np.float64))
    print(f"TabPFN-4 API: {len(train_df)} context rows, {len(test_df)} test rows, task={task}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
