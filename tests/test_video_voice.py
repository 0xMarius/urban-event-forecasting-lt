"""Spoken forms for the explainer video's voice-over (docs/video/voice.py)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "video"))

import voice  # noqa: E402


class SpokenTests(unittest.TestCase):
    def test_spoken_forms(self):
        self.assertEqual(voice.spoken("TabPFN-4 beat persistence: RMSLE 0.461 vs 0.485."),
                         "Tab P F N four beat persistence: R M S L E 0.461 vs 0.485.")
        self.assertEqual(voice.spoken("NOTAM ROC AUC"), "no-tam R O C, A-U-C")
        self.assertEqual(voice.spoken("AUC 0.944"), "A-U-C 0.944")  # "A U C" is read with a schwa
        self.assertEqual(voice.spoken("112 calls"), "one one two calls")
        self.assertEqual(voice.spoken("TabPFN-3.5 and TabPFN"), "Tab P F N three point five and Tab P F N")

    def test_portal_name(self):
        self.assertEqual(voice.spoken("portal, get.data.gov.lt."), "portal, get dot data dot gov dot L T.")

    def test_112_only_as_a_whole_number(self):
        self.assertEqual(voice.spoken("RMSLE 1.112"), "R M S L E 1.112")

    def test_percent_and_names(self):
        self.assertEqual(voice.spoken("11.1% better than MLP-PLR and two MLPs"),
                         "11.1 percent better than M L P, P L R and two M L Ps")

    def test_key_is_stable(self):
        self.assertEqual(voice.key("hello"), voice.key("hello"))
        self.assertNotEqual(voice.key("hello"), voice.key("hello."))


if __name__ == "__main__":
    unittest.main()
