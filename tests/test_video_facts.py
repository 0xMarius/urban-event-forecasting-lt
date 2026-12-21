"""Tests for docs/video/facts.py: every number in the explainer video comes from the results files."""

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "docs" / "video"
sys.path.insert(0, str(VIDEO))

import facts  # noqa: E402

F = facts.Facts.load()

NUMBER = re.compile(r"\d+\.\d+|\d+\s?%")
NAMES = re.compile("|".join(re.escape(n) for n in sorted({facts.display(m) for m in facts.ORIGINAL | facts.NEWER}, key=len, reverse=True)))


def number_literals(source: str, name: str = "<src>") -> list[str]:
    """Every string constant (f-string parts included) that holds a decimal number or a percentage."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and NUMBER.search(NAMES.sub("", node.value)):
            found.append(f"{name}:{node.lineno}: {node.value!r}")
    return found


class SeedTests(unittest.TestCase):
    def test_seed_values(self):
        self.assertEqual(facts.r3(F.seed("BPC category", "TabPFN-3.5").mean), "0.361")
        self.assertEqual(facts.r3(F.seed("KET article", "TabPFN-4").mean), "0.461")
        self.assertEqual(facts.r3(F.seed("NVSC", "XGBoost").mean), "0.324")
        s = F.seed("BPC leaf", "TabNet")
        self.assertEqual((facts.r3(s.lo), facts.r3(s.hi), s.n), ("0.640", "1.145", 5))

    def test_best(self):
        self.assertEqual(F.best("KET article", "naive")[0], "persistence")
        self.assertEqual(F.best("BPC category", "naive")[0], "series-mean")
        self.assertEqual(F.best("BPC category", "all")[0], "TabPFN-3.5")
        self.assertEqual(F.best("NVSC", "all")[0], "XGBoost")

    def test_skill_sign_auc_and_rmsle(self):
        self.assertEqual(facts.pct(F.skill("NVSC", "XGBoost"), 1), "11.1%")
        self.assertGreater(F.skill("NOTAM", "XGBoost"), 0)  # AUC 0.9435 vs 0.8445: better = positive
        self.assertLess(F.skill("KET article", "XGBoost"), 0)  # 0.531 vs 0.485: worse = negative
        self.assertEqual(facts.r3(F.seed("NOTAM", "yesterday-persistence").mean), "0.845")  # half-up


class OtherSourceTests(unittest.TestCase):
    def test_horizon(self):
        self.assertEqual(facts.r3(F.horizon("NVSC", "XGBoost", 6)), "0.392")

    def test_horizon_missing_is_none(self):
        self.assertIsNone(F.horizon("NVSC", "XGBoost", 2))

    def test_weather_from_report(self):
        self.assertEqual(F.weather("NVSC", "XGBoost"), (0.331, 0.327))
        self.assertEqual(F.weather("BPC category", "Persistence"), (0.466, 0.466))  # one value in the table

    def test_chars(self):
        self.assertEqual(int(F.chars("NVSC")["periods_train"]), 150)
        for (_, panel), (seen, total) in facts.TABPFN_CONTEXT.items():
            self.assertEqual(total, int(F.chars(panel)["periods_train"]))
            self.assertLess(seen, total)


class RunTests(unittest.TestCase):
    def test_seed_runs_match_summary(self):
        runs = F.seed_runs("BPC leaf", "TabNet")
        s = F.seed("BPC leaf", "TabNet")
        self.assertEqual(len(runs), 5)
        self.assertAlmostEqual(min(runs), s.lo, places=4)
        self.assertAlmostEqual(max(runs), s.hi, places=4)

    def test_weather_correlations_vanish_after_deseasoning(self):
        raw, adj = F.significant("nvsc", "weather", adjusted=False), F.significant("nvsc", "weather", adjusted=True)
        self.assertGreater(raw[0], 0)
        self.assertEqual(adj[0], 0)  # report: no significant weather correlation after removing seasonality
        self.assertGreater(adj[1], 0)


class LiteralTests(unittest.TestCase):
    def test_number_literal_checker_flags_samples(self):
        src = 'say(f"RMSLE 0.461 vs {x}")\nsay("11% better")\nsay("TabPFN-4 and 112 calls")\nmove(0.35)\nbox("TabPFN-3.5 local, TabPFN-2.5")\n'
        self.assertEqual(len(number_literals(src)), 2)  # the decimal and the percentage, not model names or layout numbers

    def test_no_number_literals(self):
        found = [hit for f in sorted(VIDEO.glob("ch_*.py")) for hit in number_literals(f.read_text(encoding="utf-8"), f.name)]
        self.assertEqual(found, [], "numbers in captions must come from facts:\n" + "\n".join(found))


if __name__ == "__main__":
    unittest.main()
