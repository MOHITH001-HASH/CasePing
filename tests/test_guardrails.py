"""Tests for deterministic Step 7 guardrails (no invented sections/quotes, status flags, inactive sections)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.guardrails import apply_guardrails
from src.models import IngredientStatus, LawSection, RetrievalCandidate, VerifiedSection
from src.storage.sqlite_store import SQLiteLawStore


class TestGuardrails(unittest.TestCase):
    def test_rejects_invented_section_and_enforces_db_text_and_quote_check(self) -> None:
        case_text = "On 14 August 2024, Suresh quietly walked away with the bicycle without consent."
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections(
                [
                    LawSection(
                        act="BNS",
                        law_type="criminal",
                        section="303",
                        title="Theft",
                        text="CANONICAL DB TEXT FOR THEFT.",
                        punishment="Up to 3 years.",
                        categories=["theft_robbery"],
                    )
                ]
            )
            store.upsert_mappings([("BNS", "303", "IPC", "378", "Theft")])

            retrieved = [
                RetrievalCandidate(act="BNS", law_type="criminal", section="303", title="Theft", score=0.9)
            ]
            llm_evals = [
                VerifiedSection(
                    act="BNS",
                    law_type="criminal",
                    section="999",
                    title="Fake",
                    status="applies",
                    supporting_quote="Suresh quietly walked away",
                    reason="Hallucinated",
                    section_text="Fake text",
                ),
                VerifiedSection(
                    act="BNS",
                    law_type="criminal",
                    section="303",
                    title="Wrong Title",
                    status="applies",
                    supporting_quote="Suresh quietly walked away with the bicycle",
                    reason="Matches theft elements",
                    section_text="LLM ALTERED TEXT",
                ),
            ]

            accepted, rejected = apply_guardrails(
                act="BNS",
                module="criminal",
                case_text=case_text,
                retrieved_candidates=retrieved,
                llm_evaluations=llm_evals,
                store=store,
            )

            self.assertEqual(len(accepted), 1)
            self.assertEqual(accepted[0].section, "303")
            self.assertEqual(accepted[0].section_text, "CANONICAL DB TEXT FOR THEFT.")
            self.assertEqual(accepted[0].title, "Theft")
            self.assertTrue(accepted[0].quote_verified)
            self.assertEqual(accepted[0].equivalent_other_act[0]["section"], "378")
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["section"], "999")

    def test_unverified_quote_downgrades_applies_to_needs_more_info(self) -> None:
        case_text = "Accused took the bag from the counter."
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections(
                [LawSection(act="BNS", law_type="criminal", section="303", title="Theft", text="Theft text.")]
            )
            retrieved = [
                RetrievalCandidate(act="BNS", law_type="criminal", section="303", title="Theft", score=0.8)
            ]
            llm_evals = [
                VerifiedSection(
                    act="BNS",
                    law_type="criminal",
                    section="303",
                    title="Theft",
                    status="applies",
                    supporting_quote="Accused broke the safe with a hammer",
                    reason="Taken property",
                    section_text="Theft text.",
                )
            ]

            accepted, flagged = apply_guardrails(
                act="BNS",
                module="criminal",
                case_text=case_text,
                retrieved_candidates=retrieved,
                llm_evaluations=llm_evals,
                store=store,
            )
            self.assertEqual(accepted[0].status, "needs_more_information")
            self.assertFalse(accepted[0].quote_verified)
            self.assertEqual(len(flagged), 1)

    def test_ipc_497_status_note_and_repealed_section_rejection(self) -> None:
        case_text = "Complaint filed in 2023 alleging adultery and breach of repealed clause."
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections(
                [
                    LawSection(
                        act="IPC",
                        law_type="criminal",
                        section="497",
                        title="Adultery",
                        text="Whoever has sexual intercourse...",
                    ),
                    LawSection(
                        act="CONTRACT_1872",
                        law_type="civil",
                        section="76",
                        title="[Repealed.]",
                        text="Rep. by Sale of Goods Act.",
                        is_active=False,
                    ),
                ]
            )

            ipc_accepted, _ = apply_guardrails(
                act="IPC",
                module="criminal",
                case_text=case_text,
                retrieved_candidates=[
                    RetrievalCandidate(act="IPC", law_type="criminal", section="497", title="Adultery", score=0.7)
                ],
                llm_evaluations=[
                    VerifiedSection(
                        act="IPC",
                        law_type="criminal",
                        section="497",
                        title="Adultery",
                        status="needs_more_information",
                        supporting_quote="Complaint filed in 2023 alleging adultery",
                        reason="Text matches IPC 497",
                        section_text="...",
                    )
                ],
                store=store,
            )
            self.assertIn("Joseph Shine", ipc_accepted[0].status_note)

            civ_accepted, civ_rejected = apply_guardrails(
                act="CONTRACT_1872",
                module="civil",
                case_text=case_text,
                retrieved_candidates=[
                    RetrievalCandidate(act="CONTRACT_1872", law_type="civil", section="76", title="[Repealed.]", score=0.7)
                ],
                llm_evaluations=[
                    VerifiedSection(
                        act="CONTRACT_1872",
                        law_type="civil",
                        section="76",
                        title="[Repealed.]",
                        status="applies",
                        supporting_quote="breach of repealed clause",
                        reason="Matches",
                        section_text="...",
                    )
                ],
                store=store,
            )
            self.assertEqual(civ_accepted, [])
            self.assertIn("repealed/inactive", civ_rejected[0]["reason"])

    def test_unknown_or_not_met_ingredient_downgrades_applies_to_needs_more_info(self) -> None:
        case_text = "Wife filed for interim maintenance under HMA; her independent income is not mentioned."
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "test.db")
            store.upsert_sections(
                [
                    LawSection(
                        act="HMA_1955",
                        law_type="civil",
                        section="24",
                        title="Maintenance pendente lite",
                        text="Where in any proceeding... has no independent income sufficient for her or his support...",
                    )
                ]
            )
            accepted, flagged = apply_guardrails(
                act="HMA_1955",
                module="family",
                case_text=case_text,
                retrieved_candidates=[
                    RetrievalCandidate(
                        act="HMA_1955", law_type="civil", section="24", title="Maintenance pendente lite", score=0.9
                    )
                ],
                llm_evaluations=[
                    VerifiedSection(
                        act="HMA_1955",
                        law_type="civil",
                        section="24",
                        title="Maintenance pendente lite",
                        status="applies",
                        supporting_quote="Wife filed for interim maintenance under HMA",
                        reason="Interim maintenance sought",
                        section_text="...",
                        ingredients=[
                            IngredientStatus(ingredient="proceeding pending", status="met", evidence="filed for interim maintenance"),
                            IngredientStatus(ingredient="no independent income", status="unknown", evidence="not mentioned"),
                        ],
                    )
                ],
                store=store,
            )
            self.assertEqual(len(accepted), 1)
            self.assertEqual(accepted[0].status, "needs_more_information")
            self.assertTrue(any("no independent income" in note for note in accepted[0].guardrail_notes))
            self.assertEqual(len(flagged), 1)
            self.assertIn("Incomplete statutory ingredients", flagged[0]["reason"])


if __name__ == "__main__":
    unittest.main()
