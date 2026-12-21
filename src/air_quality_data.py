"""
Air-quality data (get.data.gov.lt, dataset gov/aaa/oro_stociu_matavimai).
==============================================================================
Downloads hourly ambient-air monitoring averages (Averages table) for the four
pollutants used in the exogenous correlation analysis - SO2, NO2, PM10, O3 -
via the Spinta API, caches them under data/, and aggregates to monthly means
for air_quality_correlations.py.

Schema notes (verified against the live API, Nov 2026):
- `code_combi` (5 chars) = code_quantity (first 3) + code_unit (last 2) - e.g.
  "06201" = quantity "062" (isoprene) in unit "01" (ppb). Each pollutant we
  want appears in exactly one unit: SO2 "00101" ppb, NO2 "00301" ppb,
  PM10 "00503" ug/m3, O3 "01201" ppb. (A single stray "012" row in another
  unit exists server-side; only the four canonical code_combis are kept.)
- `stat_num` is a {_id} reference into the Station table (22 rows,
  stat_num "0001"-"0099", several with null coordinates) - resolved via
  Station._id -> Station.stat_num.
- Filtering: `?code_combi="00101"` equality (or `startswith(...)`) works;
  `filter()` does not. Paging: each page's last row carries `_page.next`;
  pass it back QUOTED as `&page("<token>")` (unquoted token -> HTTP 500).
  Rows arrive unordered - monthly aggregation doesn't care about order.
- `atribut` = 1 on all sampled rows (kept, not filtered on).
"""

import json
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

import polars as pl

AIR_QUALITY_URL = "https://get.data.gov.lt/datasets/gov/aaa/oro_stociu_matavimai"
AIR_QUALITY_PATH = "data/air_quality_hourly.parquet"

# name -> code_combi (code_quantity + code_unit), with the unit for reporting.
POLLUTANTS = {
    "so2": ("00101", "ppb"),
    "no2": ("00301", "ppb"),
    "pm10": ("00503", "ug/m3"),
    "o3": ("01201", "ppb"),
}
PAGE_SIZE = 20000
REQUEST_PAUSE = 0.3   # seconds between page requests - be polite
MAX_RETRIES = 5

# Plausible upper bounds for hourly values (drop sentinel/garbage beyond these,
# plus anything negative). Generous - outliers stay in, junk stays out.
VALID_MAX = {"so2": 500.0, "no2": 500.0, "pm10": 2000.0, "o3": 500.0}


def _fetch(url, retries=MAX_RETRIES):
    """GET -> decoded body, retrying 5xx/connection errors with backoff."""
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=120).read().decode()
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def _jsonl_rows(body):
    """Parse a Spinta :format/jsonl page body into a list of dicts."""
    return [json.loads(line) for line in body.strip().split("\n") if line.strip()]


def _next_page_token(rows):
    """Spinta attaches `_page.next` to the last row of a page (None = last page)."""
    return rows[-1].get("_page", {}).get("next") if rows else None


def _averages_url(combi, token=None):
    url = (f'{AIR_QUALITY_URL}/Averages/:format/jsonl'
           f'?limit({PAGE_SIZE})&code_combi="{combi}"')
    if token is not None:
        url += f'&page("{quote(token, safe="")}")'
    return url


def _iter_averages(combi, fetch=_fetch):
    """Yield raw Averages row dicts for one code_combi, following _page.next."""
    token = None
    while True:
        rows = _jsonl_rows(fetch(_averages_url(combi, token)))
        if not rows:
            return
        yield from rows
        token = _next_page_token(rows)
        if token is None:
            return
        time.sleep(REQUEST_PAUSE)


def _load_station_map():
    rows = _jsonl_rows(_fetch(f"{AIR_QUALITY_URL}/Station/:format/jsonl"))
    return {r["_id"]: r["stat_num"] for r in rows}


def _download_pollutant(name, combi, raw_dir):
    """One code_combi -> data/air_quality_raw_<name>.csv. Skips if already done."""
    out = Path(raw_dir) / f"air_quality_raw_{name}.csv"
    if out.exists():
        print(f"  {name}: cached {out}")
        return out
    tmp = out.with_suffix(".csv.tmp")
    n = n_unknown = 0
    with tmp.open("w") as f:
        f.write("station,ldatetime,lvalue\n")
        for row in _iter_averages(combi):
            sid = (row.get("stat_num") or {}).get("_id")  # some rows have null stat_num
            station = STATION_MAP.get(sid, "?")
            n_unknown += station == "?"
            f.write(f"{station},{row['ldatetime']},{row['lvalue']}\n")
            n += 1
            if n % (PAGE_SIZE * 5) == 0:
                print(f"  {name}: {n} rows...")
        print(f"  {name}: {n} rows ({n_unknown} with unknown/null station ref)")
    tmp.rename(out)
    return out


STATION_MAP = {}


def download_air_quality(out_path=AIR_QUALITY_PATH, raw_dir="data"):
    """Fetch all POLLUTANTS from the Spinta API into per-pollutant CSVs under
    raw_dir/ (each skipped independently if present = resumable), then merge
    to a single long-format parquet: station, ldatetime, pollutant, lvalue."""
    out = Path(out_path)
    if out.exists():
        print(f"download_air_quality: cached {out}")
        return out
    global STATION_MAP
    STATION_MAP = _load_station_map()
    print(f"download_air_quality: {len(STATION_MAP)} stations in Station table")
    parts = [_download_pollutant(name, combi, raw_dir) for name, (combi, _u) in POLLUTANTS.items()]

    frames = []
    for (name, (_combi, _u)), part in zip(POLLUTANTS.items(), parts):
        df = pl.read_csv(part, schema_overrides={"station": pl.String}).with_columns(pollutant=pl.lit(name))
        frames.append(df)
    merged = pl.concat(frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(out)
    print(f"download_air_quality: {merged.height} rows -> {out}")
    return out


def _monthly(hourly):
    return (
        hourly.with_columns(
            year=pl.col("ldatetime").str.slice(0, 4).cast(pl.Int32),
            month_num=pl.col("ldatetime").str.slice(5, 2).cast(pl.Int32),
        )
        .with_columns(period=pl.col("year") * 12 + pl.col("month_num"))
    )


def _valid(hourly):
    dropped_neg = hourly.filter(pl.col("lvalue") < 0).height
    dropped_big = sum(
        hourly.filter((pl.col("pollutant") == name) & (pl.col("lvalue") > hi)).height
        for name, hi in VALID_MAX.items()
    )
    keep = pl.col("lvalue") >= 0
    for name, hi in VALID_MAX.items():
        keep &= (pl.col("pollutant") != name) | (pl.col("lvalue") <= hi)
    return hourly.filter(keep), dropped_neg, dropped_big


def load_air_quality_monthly(path=AIR_QUALITY_PATH):
    """National monthly mean per pollutant: columns period, so2, no2, pm10, o3.
    Drops negative and impossibly-large hourly values (reports counts)."""
    download_air_quality(path)
    hourly = _monthly(pl.read_parquet(path))
    hourly, dropped_neg, dropped_big = _valid(hourly)
    monthly = (
        hourly.group_by(["period", "pollutant"])
        .agg(pl.col("lvalue").mean())
        .pivot(on="pollutant", index="period", values="lvalue")
        .sort("period")
    )
    stations = (
        hourly.group_by("pollutant")
        .agg(pl.col("station").n_unique().alias("n_stations"))
        .sort("pollutant")
    )
    print(f"load_air_quality_monthly: {monthly.height} months "
          f"({monthly['period'].min()} - {monthly['period'].max()}), "
          f"dropped {dropped_neg} negative + {dropped_big} out-of-range values")
    for row in stations.iter_rows(named=True):
        print(f"  {row['pollutant']}: {row['n_stations']} stations")
    return monthly


def load_air_quality_monthly_by_station(path=AIR_QUALITY_PATH):
    """Per-station variant: columns period, station, so2, no2, pm10, o3."""
    download_air_quality(path)
    hourly = _monthly(pl.read_parquet(path))
    hourly, _, _ = _valid(hourly)
    return (
        hourly.group_by(["station", "period", "pollutant"])
        .agg(pl.col("lvalue").mean())
        .pivot(on="pollutant", index=["station", "period"], values="lvalue")
        .sort(["station", "period"])
    )


if __name__ == "__main__":
    load_air_quality_monthly()
