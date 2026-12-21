"""
NOTAM zone activation with published-NOTAM and public-holiday features.
==============================================================================
Does information beyond the booking history help forecast "will zone Z be
reserved on day D?" (notam_forecast.py)? Two exogenous feature sets:

- NOTAM coverage, from data/Pranesimas.csv: was a NOTAM covering zone Z on day D
  already published at the forecast origin? Origin = end of day D - h, the same
  information set as the lag features (lag1 = activity on D - h). A NOTAM counts
  from its issue date until a replacing NOTAM (NOTAMR) is issued, and covers the
  days of its B)-C) validity, narrowed to the days its D) schedule lists.
  notam_zones counts every zone NOTAM'd for day D (exercise days activate many).
- Lithuanian public holidays on day D (known in advance at any horizon).

At horizon 1 most NOTAMs are issued on D - 1, the same day as the booking itself
(docs/notes/notam-forecasting.md: bookings are made about a day ahead), so a
NOTAM published by the origin largely reveals the target. The "strict" variant
only uses NOTAMs issued before the origin day (cutoff D - h - 1) to show how much
of the gain is that.

XGBoost only; the split is pinned to the horizon-1 boundary at every horizon,
as in horizon_experiment.py. Writes results_local/notam_exog/{results,summary}.csv
and auc_gain.png.

    uv run python -m src.notam_exog_forecast              # horizons 1-7, 5 seeds
    uv run python -m src.notam_exog_forecast --seeds 1 --horizons 1 3
"""

import argparse
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if __package__:
    from .notam_forecast import (add_features, classification_metrics, fit_xgboost, load_panel,
                                 naive_yesterday, split_point, time_split)
    from .seeding import set_seed_offset
else:  # direct execution: python src/notam_exog_forecast.py
    from notam_forecast import (add_features, classification_metrics, fit_xgboost, load_panel,
                                naive_yesterday, split_point, time_split)
    from seeding import set_seed_offset

OUT_DIR = Path("results_local/notam_exog")
NOTAM_PATH = "data/Pranesimas.csv"
HOLIDAY_COLS = ["holiday"]
NOTAM_COLS = ["notam_cover", "notam_zones"]
VARIANTS = {  # name -> (extra feature columns, extra days of NOTAM cutoff before the origin)
    "base": ([], 0),
    "+holiday": (HOLIDAY_COLS, 0),
    "+NOTAM": (NOTAM_COLS, 0),
    "+NOTAM +holiday": (NOTAM_COLS + HOLIDAY_COLS, 0),
    "+NOTAM +holiday (strict)": (NOTAM_COLS + HOLIDAY_COLS, 1),
}

# =============================================================================
# 1. ZONE KEYS  (the same zone is spelled differently in bookings and NOTAMs)
# =============================================================================

ZONE_RE = re.compile(r"\b(EYD\d+|EYR\d+|EYTSA\d+[A-C]?|TESA\d+[A-B]?|EYVVP|EYVSE|EYVKT)\b")


def _normalise(text):
    text = text.upper()
    text = re.sub(r"\bTSA\s+(\d)", r"TSA\1", text)
    return re.sub(r"\bTESA\s+(\d)", r"TESA\1", text)


def zone_keys(text):
    """Zone designators in a text, canonical form: 'TESA 310A' -> 'EYTESA310A', 'EYD9 Pabradė' -> 'EYD9'."""
    return {("EY" + k if k.startswith("TESA") else k) for k in ZONE_RE.findall(_normalise(text))}


def zone_key(zone_name):
    keys = zone_keys(zone_name)
    return min(keys) if keys else zone_name.split()[0].upper()


# =============================================================================
# 2. NOTAM PARSING
# =============================================================================

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
WEEKDAYS = {d: i for i, d in enumerate(["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"])}


def schedule_days(schedule, start, end):
    """Dates in [start, end] on which a NOTAM's D) schedule is active.

    Handles the forms in the data: none or times only ('0600-1400', 'DAILY 0600-1400')
    -> every day; day-of-month lists and ranges ('20 0600-2300, 21-22 0600-1600'),
    optionally after a month ('NOV 30 0600-1500, DEC 01 ...'); weekday names and
    ranges ('MON-FRI 0600-1400'). Unrecognised text falls back to every day."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    if not schedule:
        return days
    text = re.sub(r"\b\d{4}\b", " ", schedule.upper())  # drop HHMM times

    weekdays = set()
    for a, b in re.findall(r"\b(MON|TUE|WED|THU|FRI|SAT|SUN)\b(?:\s*-\s*(MON|TUE|WED|THU|FRI|SAT|SUN)\b)?", text):
        lo, hi = WEEKDAYS[a], WEEKDAYS[b or a]
        weekdays |= set(range(lo, hi + 1)) if lo <= hi else set(range(lo, 7)) | set(range(0, hi + 1))

    allowed = set()  # (month or None, day of month)
    month = None
    for tok in re.finditer(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b|(\d{1,2})(?:\s*-\s*(\d{1,2}))?", text):
        if tok.group(1):
            month = MONTHS[tok.group(1)]
            continue
        lo, hi = int(tok.group(2)), int(tok.group(3) or tok.group(2))
        if 1 <= lo <= 31 and 1 <= hi <= 31 and lo <= hi:
            allowed |= {(month, d) for d in range(lo, hi + 1)}

    if allowed:
        days = [d for d in days if (d.month, d.day) in allowed or (None, d.day) in allowed]
    if weekdays:
        days = [d for d in days if d.weekday() in weekdays]
    return days


def _notam_time(raw, item):
    m = re.search(item + r"\)\s*(\d{10})", raw)
    return date(2000 + int(m.group(1)[:2]), int(m.group(1)[2:4]), int(m.group(1)[4:6])) if m else None


def parse_notam(raw, issued):
    """One NOTAM -> dict(id, replaces, issued, zones, days), or None if it names no zone
    or has no B)/C) validity. `issued` is the issue date (the dataset's `date` column)."""
    raw = raw or ""
    head = re.search(r"\((\w\d{4}/\d{2})\s*NOTAM([NRC])\s*(\w\d{4}/\d{2})?", raw)
    zones = zone_keys(raw.split("E)", 1)[-1].split("F)", 1)[0]) if "E)" in raw else set()
    start, end = _notam_time(raw, "B"), _notam_time(raw, "C")
    if not head or not zones or start is None:
        return None
    if end is None or end < start:  # C) PERM / EST without a time: treat as a one-day notice
        end = start
    d = re.search(r"D\)\s*(.*?)\s*E\)", raw)
    return {"id": head.group(1), "replaces": head.group(3) if head.group(2) == "R" else None,
            "issued": issued, "zones": zones, "days": schedule_days(d.group(1) if d else None, start, end)}


def notam_coverage(notams):
    """List of parsed NOTAMs -> one row per (zone_key, day, issued, withdrawn), where
    withdrawn is the issue date of the first NOTAM replacing it (null if never replaced)."""
    replaced_on = {}
    for n in notams:
        if n["replaces"]:
            prev = replaced_on.get(n["replaces"])
            replaced_on[n["replaces"]] = n["issued"] if prev is None else min(prev, n["issued"])
    rows = [(z, d, n["issued"], replaced_on.get(n["id"]))
            for n in notams for z in n["zones"] for d in n["days"]]
    return pl.DataFrame(rows, schema={"zone_key": pl.String, "day": pl.Date, "issued": pl.Date,
                                      "withdrawn": pl.Date}, orient="row")


def load_notam_coverage(path=NOTAM_PATH):
    df = pl.read_csv(path, infer_schema_length=0, columns=["date", "type", "raw_lt"]).filter(pl.col("type") != "SNOWTAM")
    notams = [n for issued, raw in df.select("date", "raw_lt").iter_rows()
              if (n := parse_notam(raw, date.fromisoformat(issued[:10]))) is not None]
    cov = notam_coverage(notams)
    print(f"load_notam_coverage: {len(notams)} zone NOTAMs -> {cov.height} zone-days")
    return cov


def add_notam_features(panel, coverage, horizon, extra_lag=0):
    """notam_cover: a NOTAM published by the cutoff (end of day D - horizon - extra_lag) and not
    yet replaced by then covers this zone on day D. notam_zones: how many zones (any zone,
    not only the panel's) such NOTAMs cover on day D."""
    lag = horizon + extra_lag
    known = (coverage.with_columns(cutoff=pl.col("day") - pl.duration(days=lag))
             .filter((pl.col("issued") <= pl.col("cutoff"))
                     & (pl.col("withdrawn").is_null() | (pl.col("withdrawn") > pl.col("cutoff")))))
    per_zone = known.select("zone_key", "day").unique().with_columns(notam_cover=pl.lit(1, pl.Int8))
    per_day = known.group_by("day").agg(notam_zones=pl.col("zone_key").n_unique())
    out = (panel.with_columns(zone_key=pl.col("zone_name").map_elements(zone_key, return_dtype=pl.String))
           .join(per_zone, left_on=["zone_key", "rezervation_date"], right_on=["zone_key", "day"], how="left")
           .join(per_day, left_on="rezervation_date", right_on="day", how="left")
           .with_columns(pl.col("notam_cover").fill_null(0), pl.col("notam_zones").fill_null(0))
           .drop("zone_key"))
    return out


# =============================================================================
# 3. PUBLIC HOLIDAYS  (Lithuania; Western Easter)
# =============================================================================

def easter(year):
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _first_sunday(year, month):
    d = date(year, month, 1)
    return d + timedelta(days=(6 - d.weekday()) % 7)


def lithuanian_holidays(years):
    out = set()
    for y in years:
        out |= {date(y, m, d) for m, d in [(1, 1), (2, 16), (3, 11), (5, 1), (6, 24), (7, 6), (8, 15),
                                           (11, 1), (11, 2), (12, 24), (12, 25), (12, 26)]}
        e = easter(y)
        out |= {e, e + timedelta(days=1), _first_sunday(y, 5), _first_sunday(y, 6)}  # Easter Mon; Mother's/Father's Day
    return out


def add_holiday_features(panel):
    years = range(panel["rezervation_date"].min().year, panel["rezervation_date"].max().year + 1)
    return panel.with_columns(holiday=pl.col("rezervation_date").is_in(sorted(lithuanian_holidays(years))).cast(pl.Int8))


# =============================================================================
# 4. EXPERIMENT
# =============================================================================

def build(panel, coverage, horizon, extra_lag):
    feats, zone_ids = add_features(panel, horizon=horizon)
    feats = add_notam_features(add_holiday_features(feats), coverage, horizon, extra_lag)
    return feats, zone_ids


def run(horizons, n_seeds):
    panel = load_panel()
    coverage = load_notam_coverage()
    split = split_point(add_features(panel, horizon=1)[0])
    rows = []
    for h in horizons:
        built = {lag: build(panel, coverage, h, lag) for lag in {lag for _, lag in VARIANTS.values()}}
        train0, test0 = time_split(built[0][0], split_period=split)
        y = test0["active"].to_numpy().astype(float)
        print(f"[h={h}] test positives {y.mean():.3f}; NOTAM-covered test rows {test0['notam_cover'].mean():.3f}")
        rows.append({"horizon": h, "variant": "yesterday-persistence", "seed": 0,
                     "roc_auc": classification_metrics(y, naive_yesterday(test0))["roc_auc"]})
        for seed in range(n_seeds):
            set_seed_offset(seed)
            for name, (cols, lag) in VARIANTS.items():
                feats, zone_ids = built[lag]
                train, test = time_split(feats, split_period=split)
                prob, _ = fit_xgboost(train, test, zone_ids, extra_cols=cols)
                auc = classification_metrics(test["active"].to_numpy().astype(float), prob)["roc_auc"]
                rows.append({"horizon": h, "variant": name, "seed": seed, "roc_auc": auc})
                print(f"  seed {seed} {name:<26} auc={auc:.4f}", flush=True)
    set_seed_offset(0)
    return pl.DataFrame(rows)


def summarise(results):
    base = results.filter(pl.col("variant") == "base").select("horizon", "seed", base_auc="roc_auc")
    gains = (results.join(base, on=["horizon", "seed"], how="left")
             .with_columns(gain=pl.col("roc_auc") - pl.col("base_auc")))
    return (gains.group_by("horizon", "variant")
            .agg(auc_mean=pl.col("roc_auc").mean(), auc_std=pl.col("roc_auc").std(),
                 gain_mean=pl.col("gain").mean(), gain_std=pl.col("gain").std(), n_seeds=pl.len())
            .sort("horizon", "variant"))


# Reference categorical slots 1-4 (dataviz palette), fixed order per variant.
COLORS = {"+holiday": "#257de0", "+NOTAM": "#f47230", "+NOTAM +holiday": "#00b894",
          "+NOTAM +holiday (strict)": "#f2a600"}


def plot_gain(summary, path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    for name, color in COLORS.items():
        s = summary.filter(pl.col("variant") == name).sort("horizon")
        x, yv, err = s["horizon"].to_numpy(), s["gain_mean"].to_numpy(), s["gain_std"].fill_null(0).to_numpy()
        ax.errorbar(x, yv, yerr=err, color=color, linewidth=2, marker="o", markersize=6, capsize=3, label=name)
    # Legend only: the NOTAM lines converge at long horizons, so end labels would collide.
    ax.set_xlabel("forecast horizon (days ahead)")
    ax.set_ylabel("ROC AUC gain over the base XGBoost (mean ± sd over seeds)")
    ax.set_title("NOTAM zone activation: gain from NOTAM and holiday features", loc="left", fontsize=11)
    ax.set_xticks(sorted(summary["horizon"].unique().to_list()))
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(range(1, 8)))
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = run(args.horizons, args.seeds)
    summary = summarise(results)
    results.write_csv(OUT_DIR / "results.csv")
    summary.write_csv(OUT_DIR / "summary.csv")
    plot_gain(summary, OUT_DIR / "auc_gain.png")
    with pl.Config(tbl_rows=60, float_precision=4):
        print(summary)


if __name__ == "__main__":
    main()
