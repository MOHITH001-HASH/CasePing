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
        self.assertIn("dissolved by a decree of divorce", ex_hma_13ia)
        self.assertIn("(ia)", ex_hma_13ia)
        self.assertIn("cruelty", ex_hma_13ia)
        self.assertLess(len(ex_hma_13ia), 500)

        ex_115_2 = extract_relevant_excerpt(recs[("BNS", "115")], "115(2)")
        self.assertIn("sub-section (1) of section 122", ex_115_2)
        self.assertIn("extend to one year", ex_115_2)

        ex_305_a = extract_relevant_excerpt(recs[("BNS", "305")], "305(a)")
        self.assertIn("Whoever commits theft", ex_305_a)
        self.assertIn("human dwelling", ex_305_a)

        ex_sra_16c = extract_relevant_excerpt(recs[("SPECIFIC_RELIEF_1963", "16")], "16(c)")
        self.assertIn("Specific performance of a contract cannot be enforced", ex_sra_16c)
        self.assertIn("(c)", ex_sra_16c)
        self.assertIn("ready and willing", ex_sra_16c)
        self.assertNotIn("obtained substituted performance", ex_sra_16c)

        ex_tpa_111h = extract_relevant_excerpt(recs[("TPA_1882", "111")], "111(h)")
        self.assertIn("lease of immoveable property determines", ex_tpa_111h)
        self.assertIn("(h)", ex_tpa_111h)
        self.assertIn("notice to determine", ex_tpa_111h)

        ex_cons_35 = extract_relevant_excerpt(recs[("CONSUMER_2019", "35")], "35(1)(a)")
        self.assertIn("may be filed with a District Commission", ex_cons_35)
        self.assertIn("(a) the consumer", ex_cons_35)
        self.assertIn("to whom such goods are sold", ex_cons_35)

        ex_sra_38_3 = extract_relevant_excerpt(recs[("SPECIFIC_RELIEF_1963", "38")], "38(3)")
        self.assertIn("(3) When the defendant invades or threatens to invade", ex_sra_38_3)
        self.assertIn("trustee of the property", ex_sra_38_3)


if __name__ == "__main__":
    unittest.main()
