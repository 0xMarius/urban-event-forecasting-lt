# resources/

Small input tables that the code reads and that are not raw open-data downloads.

| File | Contents | Built by |
|---|---|---|
| `lt_municipality_adjacency.csv` | Pairs of neighbouring Lithuanian municipalities (both directions), named as in NVSC's `savivaldybe` | `uv run --with shapely python scripts/build_municipality_adjacency.py` |

`lt_municipality_adjacency.csv` is derived from geoBoundaries gbOpen LTU ADM2 (boundary year 2017),
which is built from OpenStreetMap data: © OpenStreetMap contributors, available under the
Open Database License 1.0 (https://opendatacommons.org/licenses/odbl/1-0/). The derived table is
offered under the same licence.
