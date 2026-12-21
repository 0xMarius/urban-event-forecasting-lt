"""NVSC neighbour features: values from the neighbours' previous months only,
the diagnosis control excludes the municipality itself, and the committed
adjacency table is symmetric and covers every municipality."""

import unittest
from pathlib import Path

import polars as pl

from src import nvsc_neighbours as nn


def _panel():
    # municipality A borders B and C; B and C do not border each other
    counts = {("A", "x"): [1, 2, 3, 4, 5], ("B", "x"): [10, 20, 30, 40, 50],
              ("C", "x"): [100, 200, 300, 400, 500], ("A", "y"): [7, 7, 7, 7, 7]}
    rows = [{"savivaldybe": m, "diagnosis": d, "period": p + 1, "count": c}
            for (m, d), cs in counts.items() for p, c in enumerate(cs)]
    return pl.DataFrame(rows)


ADJ = pl.DataFrame({"savivaldybe": ["A", "A", "B", "C"], "neighbour": ["B", "C", "A", "A"]})


def _row(df, muni, diag, period):
    return df.filter((pl.col("savivaldybe") == muni) & (pl.col("diagnosis") == diag)
                     & (pl.col("period") == period)).row(0, named=True)


class NeighbourFeatureTests(unittest.TestCase):
    def test_neighbour_mean_of_previous_month(self):
        nb = nn.neighbour_features(_panel(), ADJ)
        a = _row(nb, "A", "x", 4)
        self.assertAlmostEqual(a["nb_lag1"], (30 + 300) / 2)            # B and C at period 3
        self.assertAlmostEqual(a["nb_rate3"], ((10 + 20 + 30) / 3 + (100 + 200 + 300) / 3) / 2)
        self.assertAlmostEqual(_row(nb, "B", "x", 4)["nb_lag1"], 3)     # only A
        # neither of A's neighbours has diagnosis y, so (A, y) gets no neighbour value
        self.assertEqual(nb.filter((pl.col("savivaldybe") == "A") & (pl.col("diagnosis") == "y")).height, 0)

    def test_diagnosis_control_excludes_own_municipality(self):
        diag = nn.diagnosis_features(_panel())
        self.assertAlmostEqual(_row(diag, "A", "x", 4)["diag_lag1"], 30 + 300)
        self.assertAlmostEqual(_row(diag, "B", "x", 4)["diag_lag1"], 3 + 300)
        self.assertAlmostEqual(_row(diag, "A", "y", 4)["diag_lag1"], 0)
        self.assertIsNone(_row(diag, "A", "x", 1)["diag_lag1"])         # no previous month


class AdjacencyTableTests(unittest.TestCase):
    def test_committed_table_is_symmetric_and_complete(self):
        path = Path(nn.ADJACENCY)
        if not path.exists():
            self.skipTest("adjacency table not present")
        adj = nn.load_adjacency(path)
        pairs = set(adj.iter_rows())
        self.assertTrue(all((b, a) in pairs for a, b in pairs))
        self.assertEqual(adj["savivaldybe"].n_unique(), 60)
        self.assertNotIn(("Vilniaus m. sav.", "Vilniaus m. sav."), pairs)


if __name__ == "__main__":
    unittest.main()
