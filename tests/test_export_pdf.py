"""Tests for sub-section extraction and illustration stripping in export_pdf."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.export_pdf import extract_relevant_excerpt

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "sections_all_8_acts.jsonl"


class TestExportPdfExcerpts(unittest.TestCase):
    def test_extracts_bns_351_3_and_bns_3_5_despite_earlier_illustrations(self) -> None:
        if not CORPUS_PATH.exists():
            self.skipTest("Canonical corpus not present")
        recs = {
            (r["act"], r["section"]): r["text"]
            for r in (json.loads(ln) for ln in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())
        }

        ex_351_3 = extract_relevant_excerpt(recs[("BNS", "351")], "351(3)")
        self.assertTrue(ex_351_3.startswith("(3) Whoever commits the offence of criminal intimidation by threatening"))
        self.assertIn("seven years", ex_351_3)
        self.assertNotIn("351. (1)", ex_351_3)

        ex_3_5 = extract_relevant_excerpt(recs[("BNS", "3")], "5")
        self.assertTrue(ex_3_5.startswith("(5) When a criminal act is done by several persons"))
        self.assertIn("common intention", ex_3_5)
        self.assertNotIn("Throughout this Sanhita", ex_3_5)

        ex_hma_13ia = extract_relevant_excerpt(recs[("HMA_1955", "13")], "13(1)(ia)")
        self.assertIn("(ia)", ex_hma_13ia)
        self.assertIn("cruelty", ex_hma_13ia)
        self.assertLess(len(ex_hma_13ia), 500)


if __name__ == "__main__":
    unittest.main()
