"""
Weather data (data/oras.csv) loading + municipality mapping: shared across
bpc_weather_forecast.py / nvsc_weather_forecast.py (and any future
<dataset>_weather_forecast.py).
==============================================================================
data/oras.csv is hourly readings - air temperature, humidity, precipitation -
from ~52 Lithuanian automated weather stations (AMS), 2013-04 to 2026-10, with
station names/coordinates but no municipality column.

Municipality -> weather-station mapping: Lithuania's AMS stations are
overwhelmingly named after the same town/district as the municipality they
sit in (e.g. "Vilniaus AMS" <-> "Vilniaus m./r. sav.") - 50 of 61 NVSC/BPC
municipalities match this way directly from the data itself, no geocoding
needed. The remaining 10 are assigned to their closest known station by hand
(STATION_OVERRIDES), using well-known Lithuanian geography (e.g. Dotnuvos AMS
sits inside Kėdainiai district; Nidos AMS is a town within Neringa
municipality) rather than external geocoding, to keep this fully
reproducible offline. "Lietuva" (a national/unspecified-location row present
in NVSC's panel, not a real municipality) maps to None, meaning "use the true
cross-station national average" instead of one station.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

WEATHER_PATH = "data/oras.csv"
WEATHER_VARS = ["oro_temp", "santyk_oro_dregme", "kritutliu_kiekis"]  # temp, humidity, precipitation
WEATHER_LAGS = (0, 1)  # months of lag used as model *features* (kept small/interpretable)
CORRELATION_LAGS = (0, 1, 2, 3)  # months of lag explored in the exploratory correlation analysis
TOP_N_CORRELATIONS = 15

# Hand-assigned nearest station for the 10 municipalities with no identically-named AMS
# station (see module docstring) - picked from well-known Lithuanian geography.
STATION_OVERRIDES = {
    "Ignalinos r. sav.": "Dūksto AMS",     # Dūkštas is a town inside Ignalina district
    "Kėdainių r. sav.": "Dotnuvos AMS",    # Dotnuva (LAMMC) is inside Kėdainiai district
    "Neringos sav.": "Nidos AMS",          # Nida is a town within Neringa municipality
    "Palangos m. sav.": "Kretingos AMS",   # Kretinga is the nearest station, ~10km inland
    "Pasvalio r. sav.": "Biržų AMS",       # closest available station to Pasvalys town
    "Radviliškio r. sav.": "Šeduvos AMS",  # Šeduva is a town inside Radviliškis district
    "Vilkaviškio r. sav.": "Kybartų AMS",  # Kybartai is a town inside Vilkaviškis district
    "Visagino sav.": "Zarasų AMS",         # closest available station to Visaginas
    "Šilalės r. sav.": "Laukuvos AMS",     # Laukuva is a town inside Šilalė district
    "Širvintų r. sav.": "Ukmergės AMS",    # closest available station to Širvintos town
}

WEATHER_FEATURE_COLS = [f"{v}_lag{lag}" for lag in WEATHER_LAGS for v in WEATHER_VARS]


# =============================================================================
# 1. WEATHER LOADING  (per-station and national monthly averages)
# =============================================================================

def load_station_weather(path=WEATHER_PATH):
    """Monthly mean of each WEATHER_VARS variable per station, plus a
    cross-station national average per month (used for a "Lietuva"-style
    unlocated panel row and for the correlation analysis)."""
    hourly = (
        pl.scan_csv(path)
        .select(["stoties_pavadinimas", "stebejimo_laikas"] + WEATHER_VARS)
        .rename({"stoties_pavadinimas": "station"})
        .with_columns(
            year=pl.col("stebejimo_laikas").str.slice(0, 4).cast(pl.Int32),
            month_num=pl.col("stebejimo_laikas").str.slice(5, 2).cast(pl.Int32),
        )
        .with_columns(period=pl.col("year") * 12 + pl.col("month_num"))
    )
    station_monthly = (
        hourly.group_by(["station", "period"]).agg([pl.col(v).mean().alias(v) for v in WEATHER_VARS]).collect()
    )
    national_monthly = (
        hourly.group_by("period").agg([pl.col(v).mean().alias(v) for v in WEATHER_VARS]).collect().sort("period")
    )
    print(f"load_station_weather: {station_monthly['station'].n_unique()} stations, "
          f"{national_monthly.shape[0]} months ({national_monthly['period'].min()} - {national_monthly['period'].max()})")
    return station_monthly, national_monthly


# =============================================================================
# 2. MUNICIPALITY -> STATION MAPPING  (name-matched, no geocoding - see module docstring)
# =============================================================================

#  "savivaldybe" values seen across the BPC/NVSC panels that aren't real municipalities -
# a national/unspecified-location catch-all (NVSC's "Lietuva") or data-quality artifact
# labels (BPC's "Nestandartizuota"/"Nežinoma", i.e. "non-standardized"/"unknown") - all get
# the true cross-station national average instead of a single nearest station.
NON_LOCATION_LABELS = {"Lietuva", "Nestandartizuota", "Nežinoma"}


def municipality_to_station(municipalities, station_names):
    """50 of 61 municipalities share their genitive place-name prefix with an
    identically-located AMS station (e.g. "Vilniaus m. sav." <-> "Vilniaus
    AMS") - matched directly from the data, no geocoding needed. The rest use
    STATION_OVERRIDES. Entries in NON_LOCATION_LABELS (not real municipalities)
    map to None, signalling "use the national average" instead of one station."""
    prefixes = {s.replace(" AMS", "").strip(): s for s in station_names}
    mapping = {}
    for m in municipalities:
        if m in NON_LOCATION_LABELS:
            mapping[m] = None
            continue
        prefix = re.sub(r"\s*(?:r\.|m\.)?\s*sav\.$", "", m).strip()
        if prefix in prefixes:
            mapping[m] = prefixes[prefix]
        elif m in STATION_OVERRIDES:
            mapping[m] = STATION_OVERRIDES[m]
        else:
            raise KeyError(f"No weather-station mapping for municipality {m!r} - add it to STATION_OVERRIDES "
                            f"or NON_LOCATION_LABELS if it isn't a real municipality")
    n_direct = sum(1 for m in mapping if m not in NON_LOCATION_LABELS and m not in STATION_OVERRIDES)
    n_national = sum(1 for m in mapping if m in NON_LOCATION_LABELS)
    print(f"municipality_to_station: {n_direct} direct name matches, "
          f"{len(STATION_OVERRIDES)} hand-assigned overrides, {n_national} non-location label(s) -> national average")
    return mapping


# =============================================================================
# 3. ATTACH WEATHER FEATURES TO A PANEL  (lag0/lag1, per WEATHER_LAGS)
# =============================================================================

def add_weather_features(panel, muni_to_station, station_monthly, national_monthly, lags=WEATHER_LAGS):
    """Joins each row's nearest-station (or national-average, for municipalities
    mapped to None) weather onto `panel` at the given lags, matched on
    (station, period). `panel` must have "savivaldybe" and "period" columns -
    works unchanged for any (municipality x ... x month) panel."""
    station_map = pl.DataFrame({"savivaldybe": list(muni_to_station.keys()), "station": list(muni_to_station.values())})
    panel = panel.join(station_map, on="savivaldybe", how="left")

    station_rows = panel.filter(pl.col("station").is_not_null())
    national_rows = panel.filter(pl.col("station").is_null())

    for lag in lags:
        lag_suffix = f"_lag{lag}"
        station_lag = (
            station_monthly.with_columns(period=pl.col("period") + lag)
            .rename({v: f"{v}{lag_suffix}" for v in WEATHER_VARS})
        )
        national_lag = (
            national_monthly.with_columns(period=pl.col("period") + lag)
            .rename({v: f"{v}{lag_suffix}" for v in WEATHER_VARS})
        )
        station_rows = station_rows.join(station_lag, on=["station", "period"], how="left")
        national_rows = national_rows.join(national_lag, on="period", how="left")

    return pl.concat([station_rows, national_rows]).drop("station").sort(["savivaldybe", "period"])


def add_national_weather_features(panel, national_monthly, lags=WEATHER_LAGS):
    """For panels with no location axis at all (e.g. KET's article x month
    panel - see docs/notes/dataset-candidates.md on why it has no municipality
    column) - attaches the true cross-station national-average weather to
    every row, matched on period only."""
    for lag in lags:
        lag_suffix = f"_lag{lag}"
        national_lag = (
            national_monthly.with_columns(period=pl.col("period") + lag)
            .rename({v: f"{v}{lag_suffix}" for v in WEATHER_VARS})
        )
        panel = panel.join(national_lag, on="period", how="left")
    return panel


# =============================================================================
# 4. CORRELATION ANALYSIS  (exploratory - uses the full panel, not train/test)
# =============================================================================

def series_weather_correlations(panel, national_monthly, group_col, value_col="count",
                                 lags=CORRELATION_LAGS, min_overlap_months=24):
    """Pearson correlation between each `group_col` value's (e.g. diagnosis,
    category) national monthly `value_col` total and national-average weather
    at each lag in `lags`. Exploratory only (not a model input) - uses the
    whole panel, since there's no train/test leakage concern for a plain
    correlation check. `min_overlap_months` guards against trusting a
    correlation computed from too few overlapping months (lower it for a
    short panel like BPC's ~20 months - see that script's own call)."""
    national_totals = panel.group_by([group_col, "period"]).agg(pl.col(value_col).sum().alias(value_col))

    rows = []
    for lag in lags:
        lagged = national_monthly.with_columns(period=pl.col("period") + lag)
        joined = national_totals.join(lagged, on="period", how="inner")
        for var in WEATHER_VARS:
            per_group = joined.select([group_col, value_col, var]).drop_nulls()
            for key, sub in per_group.group_by(group_col):
                if sub.height < min_overlap_months:
                    continue
                corr = np.corrcoef(sub[value_col].to_numpy(), sub[var].to_numpy())[0, 1]
                if np.isfinite(corr):
                    rows.append({group_col: key[0], "weather_var": var, "lag": lag, "corr": corr, "n_months": sub.height})
    return pl.DataFrame(rows)


def plot_correlation_chart(corr_table, group_col, top_n=TOP_N_CORRELATIONS, out_path="weather_correlations.png", title=None):
    top = corr_table.sort(pl.col("corr").abs(), descending=True).head(top_n)
    labels = [
        f"{str(row[group_col])[:28]}  /  {row['weather_var']} (lag {row['lag']})"
        for row in top.iter_rows(named=True)
    ]
    values = top["corr"].to_list()
    colors = ["#16a34a" if v > 0 else "#dc2626" for v in values]

    fig, ax = plt.subplots(figsize=(10, 0.4 * len(labels) + 2))
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson correlation (national monthly total vs. national weather)")
    ax.set_title(title or f"Weather correlations: top {top_n} {group_col}/weather-variable/lag combinations")
    fig.tight_layout()

    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out


def plot_model_comparison(results, models, title, out_path="weather_model_comparison.png"):
    configs = ["baseline", "+ weather"]
    colors = {"baseline": "#6b7280", "+ weather": "#2563eb"}

    fig, ax = plt.subplots(figsize=(max(7.5, 2.2 * len(models)), 5))
    x = np.arange(len(models))
    width = 0.35
    for i, config in enumerate(configs):
        values = [results[(m, config)] for m in models]
        bars = ax.bar(x + (i - 0.5) * width, values, width, color=colors[config], label=config)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("RMSLE (lower is better)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out
