"""Tests for deterministic criminal, civil, and family statute selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.law_selector import select_criminal_act, select_laws_for_case
from src.models import CaseExtraction, FamilyMetadata


class TestLawSelector(unittest.TestCase):
    def test_before_july_2024_selects_ipc(self) -> None:
        plan, review = select_criminal_act("2024-06-30")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.act, "IPC")
        self.assertFalse(plan.needs_human_review)
        self.assertIsNone(review)

    def test_on_july_1_2024_selects_bns(self) -> None:
        plan, _ = select_criminal_act("2024-07-01")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.act, "BNS")
        self.assertFalse(plan.needs_human_review)

    def test_after_july_2024_indian_format_selects_bns(self) -> None:
        plan, _ = select_criminal_act("18 September 2024")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.act, "BNS")
        self.assertFalse(plan.needs_human_review)

    def test_continuing_offence_spanning_transition_flags_human_review(self) -> None:
        plan, review = select_criminal_act("2024-06-10", "2024-07-25")
        self.assertIsNotNone(plan)
        self.assertEqual(plan.act, "BNS")
        self.assertTrue(plan.needs_human_review)
        self.assertIsNotNone(review)

    def test_unclear_or_missing_date_flags_human_review(self) -> None:
        plan_missing, review_missing = select_criminal_act(None)
        self.assertIsNone(plan_missing)
        self.assertIsNotNone(review_missing)

        plan_unclear, review_unclear = select_criminal_act("2024-08-01", date_unclear=True)
        self.assertIsNone(plan_unclear)
        self.assertIsNotNone(review_unclear)

    def test_civil_specific_relief_and_consumer_date_flags(self) -> None:
        extraction = CaseExtraction(
            summary="Older contract and older consumer dispute",
            law_domains=["civil"],
            civil_domains=["specific_relief", "consumer"],
            event_date="2017-05-10",
        )
        res = select_laws_for_case(extraction)
        acts = {p.act: p for p in res.selected_acts}
        self.assertIn("SPECIFIC_RELIEF_1963", acts)
        self.assertIn("CONSUMER_2019", acts)
        self.assertTrue(acts["SPECIFIC_RELIEF_1963"].needs_human_review)
        self.assertTrue(acts["CONSUMER_2019"].needs_human_review)
        self.assertTrue(res.civil_disclaimer_required)

    def test_family_missing_info_never_guesses_from_names(self) -> None:
        extraction = CaseExtraction(
            summary="Divorce petition between Ramesh and Fatima",
            people=["Ramesh", "Fatima"],
            law_domains=["family"],
            family_metadata=FamilyMetadata(is_family_matter=True),
        )
        res = select_laws_for_case(extraction)
        self.assertEqual(res.selected_acts, [])
        self.assertTrue(res.needs_human_review)
        self.assertGreaterEqual(len(res.missing_info_questions), 3)

    def test_family_uttarakhand_and_cruelty_selects_hma_and_bns(self) -> None:
        extraction = CaseExtraction(
            summary="Hindu marriage divorce with cruelty",
            law_domains=["family"],
            offence_date_start="2025-01-10",
            family_metadata=FamilyMetadata(
                is_family_matter=True,
                marriage_type="religious",
                religion="Hindu",
                state="Uttarakhand",
                marriage_date="2021-02-14",
                grounds=["cruelty"],
                cruelty_alleged=True,
            ),
        )
        res = select_laws_for_case(extraction)
        acts = {p.act for p in res.selected_acts}
        self.assertEqual(acts, {"HMA_1955", "BNS"})
        self.assertTrue(res.needs_human_review)
        self.assertTrue(any("Uttarakhand" in r for r in res.review_reasons))

    def test_custom_act_override(self) -> None:
        res = select_laws_for_case(CaseExtraction(summary="Synthetic test"), custom_act="synthetic")
        self.assertEqual(res.primary_act, "SYNTHETIC")
        self.assertFalse(res.needs_human_review)

    def test_month_year_onwards_date_fallback_for_family_dowry_cruelty(self) -> None:
        case_text = (
            "Petitioner Kavita and respondent Rohit are Hindus married on 20 November 2020 in Jaipur, Rajasthan. "
            "From August 2024 onwards, Rohit harassed Kavita with unlawful dowry demands and cruelty."
        )
        # Even if LLM omitted offence_date_start and cruelty_alleged, deterministic code reads both
        extraction = CaseExtraction(
            summary="Divorce and dowry cruelty",
            law_domains=["family"],
            date_unclear=True,
            family_metadata=FamilyMetadata(
                is_family_matter=True,
                marriage_type="religious",
                religion="Hindu",
                state="Rajasthan",
                marriage_date="2020-11-20",
                grounds=["cruelty"],
                cruelty_alleged=False,
            ),
        )
        res = select_laws_for_case(extraction, case_text=case_text)
        acts = {p.act for p in res.selected_acts}
        self.assertEqual(acts, {"HMA_1955", "BNS"})
        self.assertFalse(res.needs_human_review)
        bns_plan = next(p for p in res.selected_acts if p.act == "BNS")
        self.assertIn("assumed first of month", bns_plan.reason.lower())

    def test_property_damage_tort_does_not_pick_tpa_and_adds_coverage_note(self) -> None:
        case_text = (
            "On 12 May 2024, neighbour Harish entered the fenced agricultural plot without permission "
            "and deliberately smashed the irrigation pump causing Rs. 45,000 in damage to property."
        )
        extraction = CaseExtraction(
            summary="Trespass and property damage",
            law_domains=["criminal", "civil"],
            offence_date_start="2024-05-12",
            relief_sought=["damages"],
        )
        res = select_laws_for_case(extraction, case_text=case_text)
        acts = {p.act for p in res.selected_acts}
        self.assertEqual(acts, {"IPC"})
        self.assertTrue(any("not covered by the loaded civil statutes" in r.lower() for r in res.review_reasons))

    def test_external_unloaded_law_notices_and_transition_date_question(self) -> None:
        kolkata_res = select_laws_for_case(
            CaseExtraction(
                summary="Kolkata shop lease termination",
                law_domains=["civil"],
                civil_domains=["property"],
                event_date="2025-04-05",
            ),
            case_text="In Kolkata, landlord let out a shop on a month-to-month lease and served a notice to quit.",
        )
        tpa_plan = next(p for p in kolkata_res.selected_acts if p.act == "TPA_1882")
        self.assertTrue(any("West Bengal Premises Tenancy Act" in w for w in tpa_plan.warnings))

        span_res = select_laws_for_case(
            CaseExtraction(
                summary="Continuing breach of trust",
                law_domains=["criminal"],
                offence_date_start="2024-06-10",
                offence_date_end="2024-07-25",
            ),
            case_text="Between 10 June 2024 and 25 July 2024, manager sold wheat bags dishonestly.",
        )
        self.assertTrue(span_res.needs_human_review)
        self.assertTrue(any("exact date(s)" in q for q in span_res.missing_info_questions))


if __name__ == "__main__":
    unittest.main()
