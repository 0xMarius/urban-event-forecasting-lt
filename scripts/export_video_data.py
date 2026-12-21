"""
Export the small data files the explainer video draws from (docs/video/data/*.json).

Uses the pipelines' own load_panel functions, so the video shows the same panels as the paper.
The municipality map is geoBoundaries gbOpen LTU ADM2 (ODbL 1.0, (c) OpenStreetMap contributors),
downloaded once to docs/video/data/ltu_adm2.geojson (not in git) and simplified into ltu_map.json.

    uv run --with shapely python scripts/export_video_data.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bpc_forecast  # noqa: E402
import ket_forecast  # noqa: E402
import notam_forecast  # noqa: E402
import nvsc_forecast  # noqa: E402
from build_municipality_adjacency import API, fetch_json, to_nvsc_name  # noqa: E402
import csv  # noqa: E402

OUT = ROOT / "docs" / "video" / "data"
GEOJSON = OUT / "ltu_adm2.geojson"
SIMPLIFY_DEG = 0.005  # about 350 m; the map is about 370 km wide on screen
QCIRCLE = re.compile(r"^(\d{2})(\d{2})N(\d{3})(\d{2})E(\d{3})$")


def label(period):
    return f"{(period - 1) // 12}-{(period - 1) % 12 + 1:02d}"


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {name}.json")


def test_from(table3_panel):
    """First test period as the experiments used it (Table 3, results_local/dataset_characteristics.csv)."""
    with open(ROOT / "results_local/dataset_characteristics.csv", encoding="utf-8") as f:
        r = next(r for r in csv.DictReader(f) if r["panel"] == table3_panel)
    return int(r["last"]) - int(r["periods_test"]) + 1  # the test months are contiguous


def national(panel, table3_panel):
    t = panel.group_by("period").agg(pl.col("count").sum()).sort("period")
    periods = t["period"].to_list()
    return {"periods": periods, "labels": [label(p) for p in periods], "cases": [int(c) for c in t["count"]],
            "test_from": test_from(table3_panel)}


def nvsc_series(panel):
    start = test_from("NVSC")
    real = panel.filter(pl.col("savivaldybe") != "Lietuva")
    # the largest series that has cases in at least 95% of its training months (a readable example)
    stats = (real.group_by("savivaldybe", "diagnosis")
             .agg(pl.col("count").sum().alias("total"),
                  (pl.col("count").filter(pl.col("period") < start) > 0).mean().alias("nonzero_train"))
             .filter(pl.col("nonzero_train") >= 0.95).sort("total", descending=True))
    top = stats.row(0)
    s = real.filter((pl.col("savivaldybe") == top[0]) & (pl.col("diagnosis") == top[1])).sort("period")
    out = {"muni": top[0], "diagnosis": top[1], "periods": s["period"].to_list(),
           "labels": [label(p) for p in s["period"]], "cases": [int(c) for c in s["count"]], "test_from": start}
    for method, key in [("XGBoost", "xgboost"), ("persistence", "persistence")]:
        p = (pl.read_parquet(ROOT / f"results_local/predictions/nvsc/{method}.parquet")
             .filter((pl.col("savivaldybe") == top[0]) & (pl.col("diagnosis") == top[1])).sort("period"))
        out[key] = [round(float(v), 3) for v in p["pred"]]
    return out


def notam_zones():
    panel = notam_forecast.load_panel()
    days = sorted(panel["rezervation_date"].unique().to_list())
    msgs = pl.read_csv(ROOT / "data/Pranesimas.csv", infer_schema_length=0)
    names = sorted({n.strip() for n in panel["zone_name"].unique()})
    code_of = {n: (n if n.startswith("TESA") else n.split()[0]) for n in names}
    pats = {c: re.compile(rf"(?<![A-Z0-9]){re.escape(c)}(?![A-Z0-9])") for c in set(code_of.values())}
    circles = {}
    for coords, text in zip(msgs["coordinates"], msgs["raw_lt"]):
        body = (text or "").split("E)", 1)[-1]
        codes = {c for c, p in pats.items() if p.search(body)}
        m = QCIRCLE.match(coords or "")
        if len(codes) == 1 and m:
            d1, m1, d2, m2, r = (int(x) for x in m.groups())
            if r * 1.852 < 100:  # skip FIR-wide circles
                circles.setdefault(codes.pop(), Counter())[(d1 + m1 / 60, d2 + m2 / 60, r * 1.852)] += 1
    zones, missing, missing_days = [], [], 0
    for name, g in panel.group_by("zone_name"):
        name = name[0].strip()
        act = dict(zip(g["rezervation_date"].to_list(), g["active"].to_list()))
        active = [int(act.get(d, 0)) for d in days]
        code = code_of[name]
        if code in circles:
            lat, lon, r_km = circles[code].most_common(1)[0][0]
            zones.append({"zone": name, "lat": round(lat, 4), "lon": round(lon, 4), "r_km": round(r_km, 2), "active": active})
        else:
            missing.append(name)
            missing_days += sum(active)
    zones.sort(key=lambda z: z["zone"])
    return {"days": [str(d) for d in days], "zones": zones, "missing_zones": sorted(missing),
            "missing_active_days": missing_days}


def municipality_map(nvsc_panel, bpc_panel):
    from shapely.geometry import shape

    if not GEOJSON.exists():
        meta = fetch_json(API, 60)
        GEOJSON.write_text(json.dumps(fetch_json(meta["gjDownloadURL"], 120)), encoding="utf-8")
    feats = json.loads(GEOJSON.read_text(encoding="utf-8"))["features"]
    nv = dict(nvsc_panel.group_by("savivaldybe").agg(pl.col("count").sum()).iter_rows())
    bp = dict(bpc_panel.group_by("savivaldybe").agg(pl.col("count").sum()).iter_rows())
    totals, shapes = {}, []
    for f in feats:
        name = f["properties"]["shapeName"]
        nvsc_name = to_nvsc_name(name)
        totals[name] = {"nvsc_name": nvsc_name, "nvsc": int(nv.get(nvsc_name, 0)), "bpc": int(bp.get(nvsc_name, 0))}
        geom = shape(f["geometry"]).simplify(SIMPLIFY_DEG, preserve_topology=True)
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        c = shape(f["geometry"]).representative_point()
        shapes.append({"name": name, "nvsc_name": nvsc_name, "centre": [round(c.x, 4), round(c.y, 4)],
                       "polygons": [{"outer": [[round(x, 4), round(y, 4)] for x, y in p.exterior.coords[:-1]],
                                     "holes": [[[round(x, 4), round(y, 4)] for x, y in h.coords[:-1]] for h in p.interiors]}
                                    for p in polys if p.area > 1e-5]})
    return totals, shapes


def main():
    nvsc, diagnoses, munis = nvsc_forecast.load_panel()
    ket, _ = ket_forecast.load_panel()
    bpc, _, _ = bpc_forecast.load_panel()
    write("nvsc_national", national(nvsc, "NVSC"))
    write("ket_national", national(ket, "KET article"))
    write("nvsc_series", nvsc_series(nvsc))
    write("panel_dims", {"NVSC": {"munis": len(munis), "diagnoses": len(diagnoses), "months": nvsc["period"].n_unique()}})
    write("notam_zones", notam_zones())
    totals, shapes = municipality_map(nvsc, bpc)
    write("muni_totals", totals)
    write("ltu_map", shapes)


if __name__ == "__main__":
    main()
