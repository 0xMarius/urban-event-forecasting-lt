"""hhh4 (R) on a tiny synthetic panel: output shape, fallback statuses, and the
point forecasts' ordering. Skipped when Rscript or the surveillance package is missing."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from src import nvsc_hhh4 as nh

UNITS = ["Alytaus m. sav.", "Alytaus r. sav.", "Lietuva"]  # the first two are neighbours
N_MONTHS, N_TEST = 40, 8


def _rscript_with_surveillance():
    try:
        rscript = nh.find_rscript()
    except SystemExit:
        return None
    if not shutil.which(rscript) and not Path(rscript).exists():
        return None
    ok = subprocess.run([rscript, "-e", "quit(status = !requireNamespace('surveillance', quietly = TRUE))"],
                        capture_output=True)
    return rscript if ok.returncode == 0 else None


@unittest.skipUnless(Path(nh.R_SCRIPT).exists(), "R script missing")
class Hhh4RTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rscript = _rscript_with_surveillance()
        if cls.rscript is None:
            raise unittest.SkipTest("Rscript with the surveillance package not available")

    def test_synthetic_panel(self):
        rng = np.random.default_rng(0)
        rows = []
        for diag, scale in [("common", 20.0), ("never", 0.0)]:
            for u, unit in enumerate(UNITS):
                for t in range(N_MONTHS):
                    lam = scale * (1 + u) * (1.5 + np.sin(2 * np.pi * t / 12))
                    rows.append({"savivaldybe": unit, "diagnosis": diag, "period": 1000 + t,
                                 "count": int(rng.poisson(lam)) if scale else 0})
        split = 1000 + N_MONTHS - N_TEST
        with tempfile.TemporaryDirectory() as tmp:
            pl.DataFrame(rows).write_csv(Path(tmp) / "panel.csv")
            subprocess.run([self.rscript, str(nh.R_SCRIPT), tmp, str(split)], check=True, capture_output=True)
            preds = pl.read_csv(Path(tmp) / "predictions.csv", null_values=["NA"])
            fits = pl.read_csv(Path(tmp) / "fits.csv", null_values=["NA"])

        self.assertEqual(preds.height, 2 * len(UNITS) * N_TEST)
        self.assertEqual(sorted(preds["period"].unique().to_list()), list(range(split, 1000 + N_MONTHS)))
        status = dict(fits.select("diagnosis", "status").iter_rows())
        self.assertIn(status["common"], {"full", "no_ne", "simple"})
        self.assertEqual(status["never"], "persistence")  # no training cases

        common = preds.filter(pl.col("diagnosis") == "common")
        mean, logopt, median = (common[c].to_numpy() for c in ["mean", "logopt", "median"])
        self.assertTrue((mean > 0).all())
        self.assertTrue((logopt <= mean + 1e-9).all())       # Jensen: expm1(E log1p Y) <= E Y
        np.testing.assert_allclose(median, np.round(median))  # negative-binomial median is an integer
        self.assertTrue((preds.filter(pl.col("diagnosis") == "never")["mean"] == 0).all())


if __name__ == "__main__":
    unittest.main()
