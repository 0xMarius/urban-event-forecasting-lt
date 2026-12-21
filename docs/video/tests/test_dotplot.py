import unittest

from manim import Line

import ch_results as cr


class DotplotTests(unittest.TestCase):
    def spread(self, panel):
        """Trained methods whose five seeds do not all agree: each needs a visible range line."""
        return len([m for m in cr.TRAINED if m in cr.F.methods(panel) and cr.F.seed(panel, m).hi > cr.F.seed(panel, m).lo])

    def ranges(self, panel):
        return [m for m in cr.dotplot(panel) if type(m) is Line]

    def test_every_on_scale_method_has_a_range_line_rmsle(self):
        # NVSC: lower is better, so the axis is flipped; every trained model is on the scale
        self.assertEqual(len(self.ranges("NVSC")), self.spread("NVSC"))

    def test_every_on_scale_method_has_a_range_line_auc(self):
        self.assertEqual(len(self.ranges("NOTAM")), self.spread("NOTAM"))

    def test_off_scale_line_stays_clear_of_its_label(self):
        g = cr.dotplot("KET article")
        labels = [m for m in g if "off scale" in getattr(m, "plain", "")]
        self.assertTrue(labels)
        for lab in labels:
            y = lab.get_center()[1]
            for ln in (m for m in g if type(m) is Line and abs(m.get_start()[1] - y) < 1e-6):
                self.assertGreater(min(ln.get_start()[0], ln.get_end()[0]), lab.get_right()[0])

if __name__ == "__main__":
    unittest.main()
