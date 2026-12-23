"""Step 7: Deterministic code guardrails preventing hallucinated sections, quotes, and text."""

from __future__ import annotations

import re
from typing import Literal

from src.categories import IPC_STATUS_NOTES
from src.models import RetrievalCandidate, VerifiedSection
from src.storage.sqlite_store import SQLiteLawStore

_WS_RE = re.compile(r"\s+")


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip()).lower()


def quote_exists_in_case(quote: str, case_text: str, *, _norm_case_text: str | None = None) -> bool:
    """Verify that the supporting quote actually appears in the case file (whitespace-normalized)."""
    q = _normalize_ws(quote)
    if not q:
        return False
    haystack = _norm_case_text if _norm_case_text is not None else _normalize_ws(case_text)
    return q in haystack


def apply_guardrails(
    *,
    act: str,
    module: Literal["criminal", "civil", "family"],
    case_text: str,
    retrieved_candidates: list[RetrievalCandidate],
    llm_evaluations: list[VerifiedSection],
    store: SQLiteLawStore,
) -> tuple[list[VerifiedSection], list[dict[str, str]]]:
    """
    Enforce hard invariants from Section 6 of the project plan in O(N + |T|):
    1. Reject any section number not present in `retrieved_candidates` (no invented sections).
    2. Reject inactive/repealed statutory sections.
    3. Verify every supporting quote against pre-normalized `case_text` (normalized once).
    4. Replace section title, text, exceptions, punishment, and status notes via O(1) store cache.
    """
    allowed_sections = {c.section for c in retrieved_candidates}
    norm_case_text = _normalize_ws(case_text)
    sec_numbers = [item.section for item in llm_evaluations if item.section in allowed_sections]
    db_sec_map = store.get_sections_by_numbers(act, sec_numbers)

    accepted: list[VerifiedSection] = []
    rejected_or_flagged: list[dict[str, str]] = []
    act_upper = act.upper()

    for item in llm_evaluations:
        if item.section not in allowed_sections:
            rejected_or_flagged.append(
                {
                    "act": act_upper,
                    "section": item.section,
                    "reason": f"Rejected by guardrail: section '{item.section}' was not in retrieved candidates.",
                }
            )
            continue

        db_sec = db_sec_map.get(item.section.strip())
        if db_sec is None:
            rejected_or_flagged.append(
                {
                    "act": act_upper,
                    "section": item.section,
                    "reason": f"Rejected by guardrail: section '{item.section}' not found in SQLite store for {act}.",
                }
            )
            continue

        if not db_sec.is_active:
            rejected_or_flagged.append(
                {
                    "act": db_sec.act,
                    "section": db_sec.section,
                    "reason": f"Rejected by guardrail: {db_sec.act} Section {db_sec.section} is marked repealed/inactive.",
                }
            )
            continue

        notes: list[str] = list(item.guardrail_notes)
        has_valid_quote = quote_exists_in_case(
            item.supporting_quote, case_text, _norm_case_text=norm_case_text
        )
        status = item.status
        cleaned_quote = item.supporting_quote
        if status == "background" and not has_valid_quote:
            cleaned_quote = ""

        if status == "applies" and not has_valid_quote:
            status = "needs_more_information"
            notes.append(
                "Supporting quote could not be verified verbatim in case file; downgraded for lawyer review."
            )
            rejected_or_flagged.append(
                {
                    "act": db_sec.act,
                    "section": db_sec.section,
                    "reason": f"Unverified quote for '{item.status}' section; downgraded to 'needs_more_information'.",
                }
            )

        incomplete_ingredients = [
            ing.ingredient for ing in item.ingredients if ing.status in {"unknown", "not_met"}
        ]
        if status == "applies" and incomplete_ingredients:
            status = "needs_more_information"
            notes.append(
                "Missing/unconfirmed statutory ingredient(s) ("
                + "; ".join(incomplete_ingredients[:3])
                + "); downgraded to 'needs_more_information'."
            )
            rejected_or_flagged.append(
                {
                    "act": db_sec.act,
                    "section": db_sec.section,
                    "reason": "Incomplete statutory ingredients for 'applies'; downgraded to 'needs_more_information'.",
                }
            )

        status_note = db_sec.status_note
        if db_sec.act == "IPC" and db_sec.section in IPC_STATUS_NOTES and not status_note:
            status_note = IPC_STATUS_NOTES[db_sec.section]

        accepted.append(
            VerifiedSection(
                act=db_sec.act,
                law_type=db_sec.law_type,
                module=module,
                section=db_sec.section,
                relevant_subsection=item.relevant_subsection,
                title=db_sec.title,
                status=status,
                supporting_quote=cleaned_quote,
                reason=item.reason,
                section_text=db_sec.text,
                exceptions=db_sec.exceptions,
                punishment=db_sec.punishment,
                is_active=db_sec.is_active,
                status_note=status_note,
                ingredients=item.ingredients,
                equivalent_other_act=store.get_equivalent_sections(db_sec.act, db_sec.section),
                quote_verified=has_valid_quote,
                guardrail_notes=notes,
            )
        )

    return accepted, rejected_or_flagged
