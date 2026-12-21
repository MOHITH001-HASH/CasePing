"""End-to-end thin-slice pipeline tests: synthetic law + mixed criminal/civil case."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.export_pdf import render_case_note_markdown
from src.ingest.bns_parser import IndianStatuteLoader
from src.ingest.chunker import chunk_sections
from src.models import LawSection
from src.pipeline import CasePingPipeline
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _MockSyntheticLLM:
    """Deterministic mock LLM implementing the extraction + verification JSON contract."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "legal intake assistant" in system_prompt:
            return {
                "summary": "Two neighbours used an autonomous drone to harvest hydroponic strawberries without permission.",
                "people": ["Priya", "two neighbours"],
                "dates": ["2025-11-05"],
                "places": ["rooftop greenhouse"],
                "relief_sought": ["prosecution"],
                "law_domains": ["criminal"],
                "offence_date_start": "2025-11-05",
                "offence_date_end": None,
                "date_unclear": False,
                "facts": [
                    {
                        "fact_id": "F1",
                        "description": "Autonomous aerial drone flew over registered rooftop greenhouse and harvested hydroponic produce without digital token",
                        "quote": "flew an autonomous aerial drone over Priya's registered rooftop greenhouse without her digital token and harvested twelve crates of hydroponic strawberries",
                        "fact_domain": "criminal",
                        "predicted_categories": ["theft_robbery", "trespass_damage"],
                    },
                    {
                        "fact_id": "F2",
                        "description": "Two neighbours acting under a shared plan",
                        "quote": "two neighbours acting under a shared plan",
                        "fact_domain": "criminal",
                        "predicted_categories": ["general"],
                    },
                ],
            }

        return {
            "evaluations": [
                {
                    "section": "901",
                    "status": "applies",
                    "supporting_quote": "flew an autonomous aerial drone over Priya's registered rooftop greenhouse without her digital token and harvested twelve crates of hydroponic strawberries",
                    "reason": "Covers autonomous drone harvesting hydroponic produce without grower token.",
                    "ingredients": [
                        {"ingredient": "autonomous aerial drone over greenhouse", "status": "met", "evidence": "F1"},
                        {"ingredient": "without grower digital token", "status": "met", "evidence": "F1"},
                    ],
                },
                {
                    "section": "905",
                    "status": "applies",
                    "supporting_quote": "two neighbours acting under a shared plan",
                    "reason": "Two persons acted with a shared plan to commit Section 901.",
                    "ingredients": [
                        {"ingredient": "two or more persons with shared plan", "status": "met", "evidence": "F2"},
                    ],
                },
            ]
        }


class _MockMixedCivilCriminalLLM:
    """Mock LLM for a mixed contract + cheating advance-payment case."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "legal intake assistant" in system_prompt:
            return {
                "summary": "Seller took an advance on 3 October 2024 with forged brochures and failed to deliver solar panels.",
                "people": ["Vikram Shah", "Anita Joshi"],
                "dates": ["2024-10-03"],
                "places": ["Pune"],
                "relief_sought": ["refund and damages", "cheating prosecution"],
                "law_domains": ["criminal", "civil"],
                "civil_domains": ["contract"],
                "offence_date_start": "2024-10-03",
                "event_date": "2024-10-03",
                "facts": [
                    {
                        "fact_id": "F1",
                        "description": "Seller falsely represented dealership with forged brochures and induced advance payment dishonestly",
                        "quote": "falsely represented himself as an authorised wholesaler of solar panels and showed forged dealership brochures",
                        "fact_domain": "criminal",
                        "predicted_categories": ["cheating_breach_of_trust"],
                    },
                    {
                        "fact_id": "F2",
                        "description": "Seller breached contract by failing to deliver 20 panels causing loss",
                        "quote": "transferred Rs. 2,40,000 to Vikram's bank account. Vikram never owned any stock",
                        "fact_domain": "civil",
                        "predicted_categories": ["contracts_damages"],
                    },
                ],
            }

        if "ACT: BNS" in user_prompt:
            return {
                "evaluations": [
                    {
                        "section": "318",
                        "status": "applies",
                        "supporting_quote": "falsely represented himself as an authorised wholesaler of solar panels and showed forged dealership brochures",
                        "reason": "Dishonest inducement from the outset via forged brochures.",
                    }
                ]
            }

        return {
            "evaluations": [
                {
                    "section": "73",
                    "status": "applies",
                    "supporting_quote": "transferred Rs. 2,40,000 to Vikram's bank account. Vikram never owned any stock",
                    "reason": "Breach of contract entitles aggrieved party to compensation for loss.",
                }
            ]
        }


class TestPipelineThinSlice(unittest.TestCase):
    def test_synthetic_law_pipeline_end_to_end(self) -> None:
        synthetic_law_path = PROJECT_ROOT / "data" / "synthetic_law" / "synthetic_code.json"
        synthetic_cases_path = PROJECT_ROOT / "data" / "synthetic_law" / "synthetic_cases.json"

        sections = IndianStatuteLoader(act="SYNTHETIC").load(synthetic_law_path)
        self.assertEqual(len(sections), 12)

        chunks = chunk_sections(sections)
        bm25 = BM25Index(chunks)
        case_one = json.loads(synthetic_cases_path.read_text(encoding="utf-8"))[0]

        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections(sections)

            pipeline = CasePingPipeline(
                settings=Settings(use_reranker=False),
                store=store,
                bm25_indexes={"SYNTHETIC": bm25},
                llm=_MockSyntheticLLM(),
            )

            note, candidates = pipeline.run(
                case_id=case_one["case_id"],
                case_text=case_one["text"],
                custom_act="SYNTHETIC",
            )

            self.assertIn("901", {c.section for c in candidates})
            self.assertIn("905", {c.section for c in candidates})
            self.assertEqual({v.section for v in note.verified_sections if v.status == "applies"}, {"901", "905"})
            self.assertIsNone(note.civil_disclaimer)

            md = render_case_note_markdown(note)
            self.assertIn("FOR LAWYER REVIEW ONLY", md)
            self.assertIn("Unauthorised Drone Harvest", md)

    def test_mixed_criminal_and_civil_case_separates_sections_and_adds_civil_disclaimer(self) -> None:
        case_text = (
            "On 3 October 2024 in Pune, accused Vikram Shah falsely represented himself as an authorised "
            "wholesaler of solar panels and showed forged dealership brochures to Anita Joshi. Relying on "
            "his promise to deliver 20 panels, Anita transferred Rs. 2,40,000 to Vikram's bank account. "
            "Vikram never owned any stock."
        )
        bns_318 = LawSection(
            act="BNS",
            law_type="criminal",
            section="318",
            title="Cheating",
            text="Whoever by deceiving any person fraudulently or dishonestly induces the person so deceived...",
            categories=["cheating_breach_of_trust"],
        )
        contract_73 = LawSection(
            act="CONTRACT_1872",
            law_type="civil",
            section="73",
            title="Compensation for loss or damage caused by breach of contract",
            text="When a contract has been broken, the party who suffers by such breach is entitled to receive compensation...",
            categories=["contracts_damages"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections([bns_318, contract_73])

            pipeline = CasePingPipeline(
                settings=Settings(use_reranker=False),
                store=store,
                bm25_indexes={
                    "BNS": BM25Index(chunk_sections([bns_318])),
                    "CONTRACT_1872": BM25Index(chunk_sections([contract_73])),
                },
                llm=_MockMixedCivilCriminalLLM(),
            )

            note, _ = pipeline.run(case_id="mixed_01", case_text=case_text)
            self.assertIsNotNone(note.civil_disclaimer)
            self.assertIn("Limitation Act", note.civil_disclaimer)
            self.assertEqual({(s.act, s.section, s.module) for s in note.verified_sections}, {
                ("BNS", "318", "criminal"),
                ("CONTRACT_1872", "73", "civil"),
            })

            md = render_case_note_markdown(note)
            self.assertIn("### Criminal Sections", md)
            self.assertIn("### Civil Sections", md)

    def test_hard_check_flags_omitted_explicit_cheating_or_mischief(self) -> None:
        case_text = "On 3 October 2024, accused deceived victim and committed cheating."
        bns_318 = LawSection(
            act="BNS",
            law_type="criminal",
            section="318",
            title="Cheating",
            text="Whoever by deceiving any person...",
            categories=["cheating_breach_of_trust"],
        )

        class _MissCheatingLLM:
            def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
                if "legal intake assistant" in system_prompt:
                    return {
                        "summary": "Cheating allegation",
                        "law_domains": ["criminal"],
                        "offence_date_start": "2024-10-03",
                        "facts": [
                            {
                                "fact_id": "F1",
                                "description": "Cheating",
                                "quote": "committed cheating",
                                "fact_domain": "criminal",
                            }
                        ],
                    }
                return {"evaluations": []}

        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections([bns_318])
            pipeline = CasePingPipeline(
                settings=Settings(use_reranker=False),
                store=store,
                bm25_indexes={"BNS": BM25Index(chunk_sections([bns_318]))},
                llm=_MissCheatingLLM(),
            )
            note, cands = pipeline.run(case_id="hard_check", case_text=case_text)
            self.assertIn("318", {c.section for c in cands})
            self.assertTrue(note.law_selection.needs_human_review)
            self.assertTrue(any("HARD CHECK WARNING" in r for r in note.law_selection.review_reasons))


if __name__ == "__main__":
    unittest.main()
