"""Checks the generated Sculta kit of the explainer video (docs/video/make_kit.py -> tpkit.sculta)."""

import json
import re
import unittest
from pathlib import Path

VIDEO = Path(__file__).resolve().parents[1] / "docs" / "video"


def inside(pt, ring):
    x, y, c = pt[0], pt[1], False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


class KitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = (VIDEO / "tpkit.sculta").read_text(encoding="utf-8")
        cls.kmap = json.loads((VIDEO / "data" / "kit_map.json").read_text(encoding="utf-8"))
        cls.geo = json.loads((VIDEO / "data" / "ltu_map.json").read_text(encoding="utf-8"))
        cls.defs = {m.group(1): m.group(0) for m in re.finditer(r"^([A-Za-z_]\w*) = .*$", cls.src, re.M)}

    def test_one_part_per_municipality(self):
        names = [f"m_{i:02d}" for i in range(60)]
        self.assertEqual(sorted(n for n in self.defs if n.startswith("m_")), names)
        self.assertEqual(len(self.kmap), 60)
        self.assertEqual(sorted(self.kmap), names)

    def test_shared_parts(self):
        for part in ("cell", "bar", "zone", "slab", "pin"):
            self.assertIn(part, self.defs)

    def test_enclosing_municipalities_have_holes(self):
        by_name = {g["name"]: g for g in self.geo}
        part_of = {v: k for k, v in self.kmap.items()}
        enclosing = set()
        for g in self.geo:
            for other in self.geo:
                if other is not g and any(inside(g["centre"], p["outer"]) for p in other["polygons"]):
                    enclosing.add(other["name"])
        self.assertGreater(len(enclosing), 0)
        for name in enclosing:
            self.assertIn("holes=", self.defs[part_of[name]], name)
            self.assertTrue(any(p["holes"] for p in by_name[name]["polygons"]), name)


if __name__ == "__main__":
    unittest.main()
