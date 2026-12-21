"""Every number the explainer video shows or says, read from the results files (stdlib only).

Sources: results_local/seeds/seed_summary.csv (5 seeds, one step ahead), results_local/horizon/<ds>_h<h>.json,
results_local/dataset_characteristics.csv, the weather table [[tab-weather]] in docs/report/report.adoc
(a single run, only recorded there) and docs/video/data/*.json (scripts/export_video_data.py).
"""

import csv
import json
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PANELS = {
    "BPC category": ("bpc", "category"),
    "BPC leaf": ("bpc", "leaf"),
    "KET article": ("ket", "article"),
    "KET part": ("ket", "part"),
    "NVSC": ("nvsc", "diagnosis-count"),
    "NOTAM": ("notam", "zone-activation"),
}
NAIVE = {"persistence", "series-mean", "yesterday-persistence", "seasonal", "zone-rate", "always-inactive"}
ORIGINAL = {"XGBoost", "Embedding MLP", "Regularized MLP", "TabNet", "FT-Transformer"}
NEWER = {"CatBoost", "TabM", "MLP-PLR", "TabPFN", "TabPFN-3.5", "TabPFN-4"}
DISPLAY = {"TabPFN": "TabPFN-2.5"}
# (model, panel): (months in the context, training months). Local TabPFN caps, HANDOFF 2026-12-21.
TABPFN_CONTEXT = {("TabPFN", "NVSC"): (8, 150), ("TabPFN", "BPC leaf"): (5, 14), ("TabPFN-3.5", "NVSC"): (20, 150)}

_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
          "sixteen seventeen eighteen nineteen twenty").split()


@dataclass(frozen=True)
class Stat:
    mean: float
    std: float
    lo: float
    hi: float
    n: int


def _round(x: float, places: str) -> Decimal:
    return Decimal(repr(x)).quantize(Decimal(places), rounding=ROUND_HALF_UP)


def r3(x: float) -> str:
    """Three decimals, rounded half-up from the stored value (0.8445 -> 0.845)."""
    return str(_round(x, "0.001"))


def pct(x: float, nd: int = 0) -> str:
    return f"{_round(x, '1' if nd == 0 else '0.' + '0' * nd)}%"


def words(n: int) -> str:
    return _WORDS[n]


def display(method: str) -> str:
    return DISPLAY.get(method, method)


class Facts:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._seeds = {}
        with open(self.root / "results_local/seeds/seed_summary.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self._seeds[(r["dataset"], r["group"], r["method"])] = Stat(
                    float(r["mean"]), float(r["std"]), float(r["min"]), float(r["max"]), int(r["n_seeds"]))
        with open(self.root / "results_local/dataset_characteristics.csv", encoding="utf-8") as f:
            self._chars = {r["panel"]: {k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)}
        self._weather = _weather_table((self.root / "docs/report/report.adoc").read_text(encoding="utf-8"))

    @classmethod
    def load(cls, root: Path = ROOT) -> "Facts":
        return cls(root)

    def seed(self, panel: str, method: str) -> Stat:
        return self._seeds[(*PANELS[panel], method)]

    def methods(self, panel: str) -> list[str]:
        ds, g = PANELS[panel]
        return [m for (d, gg, m) in self._seeds if (d, gg) == (ds, g)]

    def higher_is_better(self, panel: str) -> bool:
        return panel == "NOTAM"

    def best(self, panel: str, among: str) -> tuple[str, Stat]:
        """Best mean among 'naive', 'original' (the five original models) or 'all' (every method, naive included)."""
        pool = {"naive": NAIVE, "original": ORIGINAL}.get(among)
        if pool is None and among != "all":
            raise ValueError(f"among must be naive, original or all, not {among!r}")
        cands = [m for m in self.methods(panel) if pool is None or m in pool]
        sign = -1 if self.higher_is_better(panel) else 1
        m = min(cands, key=lambda m: sign * self.seed(panel, m).mean)
        return m, self.seed(panel, m)

    def skill(self, panel: str, method: str, vs: str = "persistence") -> float:
        """Percent improvement of method over the reference; positive = better, for RMSLE and AUC alike."""
        if vs == "best-naive":
            base = self.best(panel, "naive")[1].mean
        else:
            base = self.seed(panel, "yesterday-persistence" if panel == "NOTAM" and vs == "persistence" else vs).mean
        m = self.seed(panel, method).mean
        return (m - base) / base * 100 if self.higher_is_better(panel) else (base - m) / base * 100

    def horizon(self, panel: str, method: str, h: int) -> float | None:
        ds, g = PANELS[panel]
        f = self.root / f"results_local/horizon/{ds}_h{h}.json"
        if not f.exists():
            return None
        v = json.loads(f.read_text(encoding="utf-8")).get(g, {}).get(method)
        return None if v is None else float(v)

    def seed_runs(self, panel: str, method: str) -> list[float]:
        """The five single-seed results, from results_local/seeds/<ds>_s<k>.json."""
        ds, g = PANELS[panel]
        out = []
        for f in sorted((self.root / "results_local/seeds").glob(f"{ds}_s*.json")):
            v = json.loads(f.read_text(encoding="utf-8")).get(g, {}).get(method)
            if v is not None:
                out.append(float(v))
        return out

    def significant(self, panel_file: str, source: str, adjusted: bool, q: float = 0.05) -> tuple[int, int]:
        """(significant, tested) correlations in results_local/exog_correlations/<panel_file>.csv,
        significant = Benjamini-Hochberg q < 0.05; adjusted = after removing seasonality."""
        with open(self.root / f"results_local/exog_correlations/{panel_file}.csv", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["source"] == source and (r["adjusted"] == "true") == adjusted]
        return sum(float(r["q_value"]) < q for r in rows), len(rows)

    def weather(self, panel: str, model: str) -> tuple[float, float] | None:
        return self._weather.get((panel, model))

    def chars(self, panel: str) -> dict:
        return self._chars[panel]

    def data(self, name: str):
        return json.loads((self.root / "docs/video/data" / f"{name}.json").read_text(encoding="utf-8"))


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return v


def _weather_table(adoc: str) -> dict:
    """{(panel, model): (without, with)} from the [[tab-weather]] table; a single value means both."""
    block = adoc.split("[[tab-weather]]", 1)[1].split("|===")[1]
    rows = [[c.strip() for c in line.split("|")[1:]] for line in block.strip().splitlines() if line.startswith("|")]
    panels, out = rows[0][1:], {}
    for row in rows[1:]:
        for panel, cell in zip(panels, row[1:]):
            vals = [float(x) for x in re.findall(r"\d+\.\d+", cell)]
            out[(panel, row[0])] = (vals[0], vals[-1])
    return out
