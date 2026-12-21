# NOTAM / Pranesimas (`gov/on/notam/Pranesimas`) Explained

`data/Pranesimas.csv` is Lithuania's NOTAM (**NO**tice **T**o **A**ir **M**en) feed, scraped
from `https://get.data.gov.lt/datasets/gov/on/notam/Pranesimas`. Each row is one aeronautical
notice: a temporary restriction, hazard, closure, or other change affecting flight operations.

## Columns

```
_type, _id, _revision, _page.next, vda_id, id, date, type, reference, fir,
coordinates, koord, code, date_from, date_to, permanent, raw_lt
```

Most columns are already-parsed fields (`date_from`/`date_to`, `fir`/`code`, `coordinates`/`koord`).
`raw_lt` is the odd one out: it holds the **full raw NOTAM message text**, exactly as issued —
everything else in the row is just extracted from this same text.

## Format of `raw_lt`

It follows the standard ICAO NOTAM item layout (fields concatenated with no separators, since
newlines were stripped when scraped):

```
DAN014 190838GG EYVNYNYL190837 EUECYIYN
(A4093/26 NOTAMN
Q) EYVL/QRDCA/IV/BO /W /000/067/5535N02112E004
A) EYVL
B) 2606200600
C) 2606222100
D) 20 0600-2300, 21 0600-1600, 22 0600-2100
E) DANGER AREA EYD16 KLAIPEDA ACTIVATED
F) GND
G) 6650FT AMSL)
```

| Field | Meaning | Example |
|---|---|---|
| header | AFTN routing header | `DAN014 190838GG EYVNYNYL190837...` |
| `(A4093/26 NOTAMN` | NOTAM number + type (`N`=new, `R`=replaces, `C`=cancels) | — |
| `Q)` | qualifier line: FIR / Q-code / traffic / purpose / scope / lower-upper FL / coord+radius | `EYVL/QRDCA/IV/BO/W/000/067/5535N02112E004` |
| `A)` | affected aerodrome/FIR | `EYVL` |
| `B)` | start validity (`YYMMDDHHMM` UTC) | `2606200600` |
| `C)` | end validity | `2606222100` |
| `D)` | *(optional)* schedule — active sub-periods within `B`–`C` | `20 0600-2300, 21 0600-1600...` |
| `E)` | free-text description — the actual content | `DANGER AREA EYD16 KLAIPEDA ACTIVATED` |
| `F)` | lower vertical limit | `GND` |
| `G)` | upper vertical limit | `6650FT AMSL` |

**`SNOWTAM`s don't use this format.** A handful of rows (`type == "SNOWTAM"`, 84 of 3,736 in the
current file) are runway-condition reports with their own fixed layout instead of `A)`–`G)`
fields, e.g.:

```
(SNOWTAM 0055EYPA12011340 01 5/5/5 100/100/100 NR/NR/NR WET...)
```

**Naming note:** despite looking like it could mean "Lithuanian language," `raw_lt` is plain
English/ICAO-abbreviation text — the `lt` almost certainly denotes the **.lt / Lithuania** source
feed (there is no parallel `raw_en` column, and the text isn't translated).

## Parsing `raw_lt` into columns

`lib/notam.py` (`parse_notam()`) expands `raw_lt` into the sub-fields that *aren't* already
present as separate CSV columns, using the same `str.extract_groups()` + `struct.unnest()`
pattern as `convert_latlon()` in `main.py`:

| New column | Source | Meaning |
|---|---|---|
| `q_subject` + `q_condition` | `Q)` | 2+2 letter ICAO Q-code, e.g. `RD`+`CA` = "danger area, activated" |
| `q_traffic` | `Q)` | `I`/`V`/`IV` — IFR/VFR affected |
| `q_purpose` | `Q)` | `N`/`B`/`O` combination — purpose (immediate/briefing/operational) |
| `q_scope` | `Q)` | `A`/`E`/`W` combination — aerodrome/en-route/warning scope |
| `q_lower` / `q_upper` | `Q)` | vertical limits in flight levels |
| `schedule` | `D)` | active sub-periods, e.g. `"20 0600-2300, 21 0600-1600"` |
| `item_e` | `E)` | **the free-text description** — the most information-dense field |
| `vert_lower` / `vert_upper` | `F)` / `G)` | e.g. `"GND"` / `"6650FT AMSL"` |

Usage:

```python
import polars as pl
from lib.notam import parse_notam

notam = pl.read_csv("data/Pranesimas.csv", null_values=["<NA>", "NaN"])
notam = parse_notam(notam)

notam.group_by(["q_subject", "q_condition"]).len().sort("len", descending=True)
```

### Validation against the real file (3,736 rows)

Every row parses correctly **except the 84 `SNOWTAM` rows**, which legitimately come out null
since they don't use the `A)`–`G)` layout at all — confirmed this is exactly the `SNOWTAM` set
and not a regex bug, by grouping the null `item_e` rows by `type`.

Top `q_subject` + `q_condition` codes (i.e. what the notices are actually about):

| Code | Count | Meaning |
|---|---|---|
| `RDCA` | 1384 | Danger area activated |
| `RRCA` | 348 | Restricted area activated |
| `RMCA` | 301 | Military operating area activated |
| `OBCE` | 228 | Obstacle erected |
| `RTCA` | 197 | Temporary reserved area activated |
| `MPLC` | 61 | Multiple parking/apron closed |
| `RACA` | 60 | ATS route activated |
| `FALT` | 57 | Aerodrome facility — lighting |
| `FFCH` | 53 | Fire fighting/rescue service changed |
| `KKKK` | 50 | Checklist/administrative (trigger) NOTAM |

So the dataset is dominated by military/danger-area airspace activations, which matches what's
visible directly in the raw `E)` text (`"DANGER AREA EYD16 KLAIPEDA ACTIVATED"`,
`"RESTRICTED AREA EYR248 FOR EXER/MIL AIR OPS ACTIVATED"`, etc).

## Caveat: not a drop-in candidate for the BPC pipeline

This dataset isn't in `docs/notes/dataset-candidates.md`. Its location fields (`fir`/`code`, e.g.
`EYVL`, `EYVI`) are FIR/aerodrome identifiers, not municipalities — so it doesn't share a join
key with the BPC emergency-call data (`savivaldybe`) or the other spatial candidates there. If
it's used, it would most likely be as its own time series (e.g. "danger-area activations per
week") rather than joined spatially to the existing pipeline.
