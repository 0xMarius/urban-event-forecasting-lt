"""
Build the Lithuanian municipality adjacency table used by src/nvsc_neighbours.py.

Source: geoBoundaries gbOpen LTU ADM2 (60 municipalities, boundary year 2017),
derived from OpenStreetMap; licence ODbL 1.0, (c) OpenStreetMap contributors.
Two municipalities are neighbours when their polygons, each grown by about
50 m, intersect. That covers shared borders and the ten city municipalities
that sit inside their district municipality.

The output, resources/lt_municipality_adjacency.csv, is committed, so shapely
is only needed to rebuild it:
    uv run --with shapely python scripts/build_municipality_adjacency.py
"""

import csv
import json
import sys
import urllib.request
from pathlib import Path

from shapely.geometry import shape

API = "https://www.geoboundaries.org/api/current/gbOpen/LTU/ADM2/"
OUT = Path("resources/lt_municipality_adjacency.csv")
BUFFER_DEG = 0.0005  # about 50 m at Lithuania's latitude: closes slivers between polygons

# geoBoundaries names -> NVSC `savivaldybe` names. Lithuanian names follow a rule
# (see to_nvsc_name); these 13 are in English in the source.
ENGLISH = {
    "Alytus District Municipality": "Alytaus r. sav.",
    "Birštonas Municipality": "Birštono sav.",
    "Elektrėnai Municipality": "Elektrėnų sav.",
    "Kalvarija Municipality": "Kalvarijos sav.",
    "Kaunas District Municipality": "Kauno r. sav.",
    "Klaipėda City Municipality": "Klaipėdos m. sav.",
    "Klaipėda District Municipality": "Klaipėdos r. sav.",
    "Kretinga District Municipality": "Kretingos r. sav.",
    "Marijampolė Municipality": "Marijampolės sav.",
    "Prienai District Municipality": "Prienų r. sav.",
    "Vilkaviškis District Municipality": "Vilkaviškio r. sav.",
    "Vilnius city municipality": "Vilniaus m. sav.",
    "Šilutė District Municipality": "Šilutės r. sav.",
}


def to_nvsc_name(name):
    if name in ENGLISH:
        return ENGLISH[name]
    for long, short in [(" rajono savivaldybė", " r. sav."), (" miesto savivaldybė", " m. sav."),
                        (" savivaldybė", " sav.")]:
        if name.endswith(long):
            return name[: -len(long)] + short
    raise ValueError(f"unmapped municipality name: {name}")


def fetch_json(url, timeout):
    # The server answers 403 to urllib's default User-Agent.
    req = urllib.request.Request(url, headers={"User-Agent": "municipality-adjacency-builder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    meta = fetch_json(API, 60)
    features = fetch_json(meta["gjDownloadURL"], 120)["features"]
    names = [to_nvsc_name(f["properties"]["shapeName"]) for f in features]
    if len(set(names)) != 60:
        sys.exit(f"expected 60 distinct municipalities, got {len(set(names))}")
    grown = [shape(f["geometry"]).buffer(BUFFER_DEG) for f in features]

    pairs = sorted((names[i], names[j]) for i in range(len(names)) for j in range(len(names))
                   if i != j and grown[i].intersects(grown[j]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["savivaldybe", "neighbour"])
        w.writerows(pairs)
    degree = {n: sum(a == n for a, _ in pairs) for n in names}
    print(f"wrote {OUT}: {len(pairs) // 2} neighbour pairs, "
          f"neighbours per municipality {min(degree.values())}-{max(degree.values())}")
    for n in sorted(names, key=degree.get)[:5]:
        print(f"  fewest: {n} -> {[b for a, b in pairs if a == n]}")


if __name__ == "__main__":
    main()
