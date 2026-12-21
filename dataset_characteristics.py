"""
Panel characteristics for the report (Table 3: periods, rows, zero share,
median non-zero count), built with the exact pipeline functions main.py uses.

    uv run python dataset_characteristics.py   # -> results_local/dataset_characteristics.csv
"""
from pathlib import Path

import polars as pl

import main as m  # importing main does not start training

OUT = Path("results_local/dataset_characteristics.csv")


def describe(name, train, test, target):
    tcol = next(c for c in ("period", "rezervation_date") if c in train.columns)
    full = pl.concat([train, test], how="diagonal_relaxed")
    y = full[target].cast(pl.Float64)
    n_periods = full[tcol].n_unique()
    return {
        "panel": name,
        "time_col": tcol,
        "periods_total": n_periods,
        "periods_train": train[tcol].n_unique(),
        "periods_test": test[tcol].n_unique(),
        "first": str(full[tcol].min()),
        "last": str(full[tcol].max()),
        "rows_train": train.height,
        "rows_test": test.height,
        "series": full.height // n_periods,
        "zero_share": float((y == 0).mean()),
        "mean": float(y.mean()),
        "median_nonzero": float(y.filter(y > 0).median()),
        "p99": float(y.quantile(0.99)),
        "max": float(y.max()),
    }


def main():
    rows = []
    for g in m.BPC_GRANULARITIES:
        lc, mt = m.BPC_GRANULARITIES[g]["label_col"], m.BPC_GRANULARITIES[g]["min_total"]
        p, c, mu = m.bpc_load_panel(label_col=lc, min_category_total=mt)
        p, _, _ = m.bpc_add_features(p, c, mu, label_col=lc)
        rows.append(describe(f"BPC {g}", *m.bpc_time_split(p), "count"))
    for g in m.KET_GRANULARITIES:
        p, labels = m.ket_load_panel(granularity=g, min_total=m.KET_GRANULARITIES[g]["min_total"])
        p, _ = m.ket_add_features(p, labels, granularity=g)
        rows.append(describe(f"KET {g}", *m.ket_time_split(p), "count"))
    p, d, mu = m.nvsc_load_panel()
    p, _, _ = m.nvsc_add_features(p, d, mu)
    rows.append(describe("NVSC", *m.nvsc_time_split(p), "count"))
    p = m.notam_load_panel()
    p, _ = m.notam_add_features(p)
    rows.append(describe("NOTAM", *m.notam_time_split(p), "active"))

    df = pl.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(OUT)
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(df)


if __name__ == "__main__":
    main()
