"""Tests for PDF noise cleaning, ingestion, repealed sections, chunking, and Stage 2 theft search."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest.bns_parser import IndianStatuteLoader, clean_statute_text
from src.ingest.chunker import chunk_sections
from src.storage.bm25_index import BM25Index


class TestIngestAndChunker(unittest.TestCase):
    def test_clean_statute_text_removes_toc_hindi_and_gazette_headers(self) -> None:
        noisy = (
            "ARRANGEMENT OF SECTIONS\n"
            "303. Theft.\n"
            "THE GAZETTE OF INDIA EXTRAORDINARY\n"
            "भारतीय न्याय संहिता, 2023\n"
            "Page 1 of 10\n"
            "CHAPTER I\n"
            "303. Theft.— Whoever intends to take dishonestly any movable property."
        )
        cleaned = clean_statute_text(noisy)
        self.assertNotIn("ARRANGEMENT OF SECTIONS", cleaned)
        self.assertNotIn("THE GAZETTE OF INDIA", cleaned)
        self.assertNotIn("भारतीय", cleaned)
        self.assertNotIn("Page 1 of 10", cleaned)
        self.assertIn("303. Theft.", cleaned)

    def test_parse_raw_text_sections_and_stage2_theft_search(self) -> None:
        raw_bns = (
            "303. Theft.— Whoever, intending to take dishonestly any movable property out of the "
            "possession of any person without that person's consent, moves that property in order "
            "to such taking, is said to commit theft. Shall be punished with imprisonment up to three years.\n\n"
            "309. Robbery.— In all robbery there is either theft or extortion. When theft is robbery, "
            "the offender voluntarily causes or attempts to cause death, hurt or wrongful restraint.\n\n"
            "3(5). Common intention.— When a criminal act is done by several persons in furtherance "
            "of the common intention of all, each of such persons is liable for that act."
        )
        with tempfile.TemporaryDirectory() as tmp:
            txt_file = Path(tmp) / "bns_sample.txt"
            txt_file.write_text(raw_bns, encoding="utf-8")

            loader = IndianStatuteLoader(act="BNS", effective_from="2024-07-01")
            sections = loader.load(Path(tmp))
            self.assertEqual(len(sections), 3)

            theft = next(s for s in sections if s.section == "303")
            self.assertEqual(theft.law_type, "criminal")
            self.assertIn("theft_extortion_robbery", theft.categories)
            self.assertIn("309", theft.related)

            chunks = chunk_sections(sections, max_chunk_chars=1800)
            bm25 = BM25Index(chunks)
            hits = bm25.search("dishonestly taking movable property", top_k=3)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0][0].parent_section, "303")

    def test_repealed_contract_section_marked_inactive_and_skipped_from_chunks(self) -> None:
        raw_contract = (
            "73. Compensation for loss or damage caused by breach of contract.— When a contract "
            "has been broken, the party who suffers is entitled to receive compensation.\n\n"
            "76. [Repealed.].— Rep. by the Indian Sale of Goods Act, 1930."
        )
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "contract.txt"
            f.write_text(raw_contract, encoding="utf-8")

            sections = IndianStatuteLoader(act="CONTRACT_1872").load(Path(tmp))
            by_sec = {s.section: s for s in sections}
            self.assertEqual(by_sec["73"].law_type, "civil")
            self.assertTrue(by_sec["73"].is_active)
            self.assertFalse(by_sec["76"].is_active)

            chunks = chunk_sections(sections)
            self.assertEqual([c.parent_section for c in chunks], ["73"])

    def test_long_section_splits_by_subsection_preserving_parent(self) -> None:
        long_body = (
            "(1) First detailed clause " + ("alpha " * 90) + "\n"
            "(2) Second detailed clause " + ("beta " * 90)
        )
        with tempfile.TemporaryDirectory() as tmp:
            sec_file = Path(tmp) / "318.txt"
            sec_file.write_text(f"318. Cheating.\n{long_body}", encoding="utf-8")

            sections = IndianStatuteLoader(act="BNS").load(Path(tmp))
            chunks = chunk_sections(sections, max_chunk_chars=500)
            self.assertGreater(len(chunks), 1)
            for ch in chunks:
                self.assertEqual(ch.parent_section, "318")
                self.assertTrue(len(ch.categories) >= 1)


if __name__ == "__main__":
    unittest.main()
