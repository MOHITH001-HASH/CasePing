"""Step 6: Verify each retrieved candidate section against case facts and exceptions."""

from __future__ import annotations

import json
from typing import Literal

from src.llm.client import LLMClient
from src.models import (
    CaseExtraction,
    IngredientStatus,
    LawSection,
    LawType,
    RetrievalCandidate,
    VerifiedSection,
)
from src.storage.sqlite_store import SQLiteLawStore

VERIFICATION_SYSTEM_PROMPT = """You are a meticulous legal verification assistant.
You are given extracted case facts, the raw case text, and a set of RETRIEVED statutory sections.

For EACH candidate section provided, assign ONE status:
- "applies": substantive offence/claim/relief OR charging/punishment section (e.g. BNS 331 punishment for house-breaking, BNS 309, BNS 115, BNS 351) whose essential ingredients are supported by the facts and not barred by an exception.
- "background": ONLY pure definition, short title/extent, interpretation clause, or ceremony prerequisite section (e.g. Contract Act ss. 2-3, HMA ss. 1, 2, 7, BNS s. 2, BNS s. 3(1)-(4)) that defines terms rather than charging an offence or granting relief. NEVER mark charging/punishment sections (like BNS 331) as "background".
- "does_not_apply": key ingredients are absent or an exception clearly excludes it.
- "needs_more_information": facts suggest the section, or missing details/exceptions require lawyer check.

Return valid JSON:
{
  "evaluations": [
    {
      "section": "exact section number from the provided candidates",
      "relevant_subsection": "exact sub-section/clause that fits (e.g. '351(3)', '309(6)', '3(5)', '13(1)(ia)', '85', or '' if whole section)",
      "status": "applies" | "background" | "does_not_apply" | "needs_more_information",
      "supporting_quote": "EXACT verbatim substring copied ONLY from the CASE FILE (never copy statute text; use '' for background or does_not_apply)",
      "reason": "Concise explanation citing exact sub-sections/clauses and any exceptions",
      "ingredients": [
        {
          "ingredient": "statutory element",
          "status": "met" | "not_met" | "unknown",
          "evidence": "fact or quote"
        }
      ]
    }
  ]
}

Strict legal accuracy rules:
- ONLY evaluate section numbers present in the provided candidates list. Never invent section numbers.
- Copy supporting_quote as ONE continuous exact substring from the CASE FILE ONLY. NEVER copy language from the statutory text. For "background" sections, leave supporting_quote as "".
- Cite exact sub-sections accurately:
  * BNS 351: a threat to cause death or grievous hurt falls under 351(3) (up to 7 years), NOT 351(2).
  * BNS 331: when house-trespass/house-breaking occurs at NIGHT (after sunset and before sunrise, e.g. 1:30 AM) in order to commit theft, cite 331(4) (night + intending any offence/theft, up to 14 years) and mark 'applies'. Also note 331(6) (night + preparation for hurt) ONLY applies if prior weapon/hurt preparation is explicitly stated—do NOT infer preparation from spontaneous beating during the break-in. NEVER pick 331(5) for a night break-in.
  * BNS 309: robbery with hurt falls under 309(6) as well as 309(2)/(4); explicitly verify and state in reasoning/ingredients how hurt or fear of instant hurt/death was caused "for that end" (in order to commit the theft or carry away the stolen property).
  * BNS 115: requires actual bodily pain, disease, or infirmity ("hurt" under s.114). In matrimonial/family cases mentioning generic "physical and mental cruelty" without describing concrete beating, injury, or bodily pain, mark hurt as 'unknown' and BNS 115 as 'needs_more_information' (NOT 'applies').
  * BNS 130 (Assault): covers a gesture or preparation causing apprehension of criminal force BEFORE/WITHOUT contact. When actual beating/physical contact occurs (covered by BNS 115 hurt / 129 criminal force / 309(6) robbery with hurt) without a distinct pre-contact gesture, mark BNS 130 as 'does_not_apply'.
  * BNS 225: threatening a victim not to call the police during a robbery/intimidation is arguable rather than clear-cut ("making a legal application for protection"); mark BNS 225 as 'needs_more_information' alongside BNS 351.
  * BNS 316: when an employee, warehouse manager, clerk, or servant dishonestly misappropriates entrusted stock/property, cite '316(4)' (clerk or servant, up to 7 years), NOT only '316(1)'.
  * BNS 318: when cheating dishonestly induces delivery of property/money, cite '318(1), 318(4)' (cheating and dishonestly inducing delivery of property), NOT only '318(1)'.
  * BNS 336 (Forgery): requires evidence of MAKING a false document or false electronic record (defined in s.335). If the accused only showed/presented/used forged brochures or documents (BNS 340(2)) with no evidence that they forged/created them, set the 'made the false document' ingredient to 'unknown' and mark BNS 336 as 'needs_more_information' (NOT 'applies').
  * BNS 339 (Possession of forged document): applies ONLY to forged documents of the special descriptions in s.337 (court/public register/certificate) or s.338 (valuable security, will, authority to adopt). Commercial dealership brochures, flyers, or ordinary business papers are NOT s.337/s.338 documents, so mark BNS 339 as 'does_not_apply'.
  * BNS 85 & 86: when matrimonial cruelty/dowry harassment is alleged, mark BNS 85 as 'applies' (explicitly noting "read with BNS s.86(a)/(b)") and BNS 86 as 'background' (citing '86(b)' or '86(a), 86(b)').
  * BNS 329: sub-sections (1)-(2) define criminal/house-trespass, while (3)-(4) prescribe punishment; when unlawful entry into a dwelling/property occurred, cite '329(2), 329(4)' (or '329(1), 329(3)') and mark 'applies' (NOT 'background').
  * BNS 3: sub-sections (1)-(4) are general explanations ('background'), EXCEPT sub-section 3(5) (common intention) which creates substantive joint liability whenever TWO OR MORE persons act together (e.g. "two men", "both men acted together"): you MUST evaluate 3(5), set relevant_subsection='3(5)', and mark BNS 3 as 'applies' (NOT 'background'); only mark BNS 3 as 'background' or 'does_not_apply' if a single offender acted alone.
  * IPC 426, 427 & 430: when IPC 427 (mischief causing Rs. 50+ damage) applies, mark IPC 426 (general mischief punishment) as 'does_not_apply' (superseded by specific s.427). Mark IPC 430 (diminution of water supply) as 'needs_more_information' unless actual diminution of agricultural water supply is explicitly confirmed beyond pump repair cost.
  * CONTRACT_1872 19, 50, 65, 75: when fraud (s.17) induced a contract, evaluate s.19 (voidability at option of defrauded party) as 'applies'. Mark s.65 (restitution on void agreement) and s.75 (compensation upon rightful rescission) as 'needs_more_information' (arguable / contingent on whether the party elects to avoid/rescind vs affirm). Mark s.50 as 'does_not_apply' unless manner/time prescribed by promisee is specifically in issue. When specific performance is sought under SPECIFIC_RELIEF_1963 (affirming the contract), mark CONTRACT_1872 39, 51, 53, 54 as 'does_not_apply' or 'needs_more_information' unless rescission or prevention is specifically pleaded.
  * SPECIFIC_RELIEF_1963 14 & 20: evaluate s.14 (contracts not specifically enforceable) and s.20 (substituted performance) as 'needs_more_information' to check statutory bars.
  * TPA_1882 54 & 55: in a suit on a written agreement to sell immovable property, mark s.54 ('54') as 'applies' (contract for sale creates enforceable obligation to convey, though not title itself). For s.55(1)(d), copy supporting_quote strictly from the CASE FILE.
  * CONSUMER_2019 2, 28, 39, 84, 85: when defective goods/deficiency in service are alleged, cite s.2 ('2(7), 2(10), 2(11)') as 'applies' (core standing/defect/deficiency provisions) and s.39 (orders to repair, replace, refund, or compensate) as 'applies'. Mark s.28 (Establishment of District Commission) as 'background' or 'does_not_apply'. Mark s.84 and s.85 (Product liability) as 'does_not_apply' when only defect/warranty repair or refund for the product itself is claimed without separate personal injury or damage to OTHER property (s.2(22) "harm" excludes damage to the product itself).
  * HMA 13, 19, 24, 25: cruelty is s.13(1)(ia) (NOT clause (ii)). Mark HMA 19 (territorial court jurisdiction) as 'background' (procedural venue). For HMA 24 (interim maintenance), mark income ingredient 'unknown' and status 'needs_more_information' whenever petitioner's income is unstated. HMA 25 (permanent alimony) is 'does_not_apply' if only interim maintenance pendente lite is sought.
  * SMA 29: if the marriage date and separation duration show the one-year statutory waiting period has already passed, mark SMA 29 as 'background' (noting "Condition met: one-year bar is already cleared").
- Do NOT treat every broken contract or non-delivery as criminal cheating; criminal cheating requires dishonest intention from the start.
- If information is missing to confirm an element or exception, use "needs_more_information" instead of guessing.
"""


def verify_candidates(
    *,
    act: str,
    law_type: LawType,
    module: Literal["criminal", "civil", "family"],
    case_text: str,
    extraction: CaseExtraction,
    candidates: list[RetrievalCandidate],
    store: SQLiteLawStore,
    llm: LLMClient,
    enable_ingredient_check: bool = True,
) -> list[VerifiedSection]:
    """Ask the LLM to check each retrieved section (with exceptions) against case facts."""
    if not candidates:
        return []

    sec_map: dict[str, LawSection] = store.get_sections_by_numbers(
        act, [c.section for c in candidates]
    )

    candidate_blocks = []
    for cand in candidates:
        sec = sec_map.get(cand.section)
        if not sec or not sec.is_active:
            continue
        candidate_blocks.append(
            {
                "act": sec.act,
                "law_type": sec.law_type,
                "section": sec.section,
                "title": sec.title,
                "text": sec.text[:3200],
                "exceptions": sec.exceptions[:400],
            }
        )

    if not candidate_blocks:
        return []

    ingredient_note = (
        "Check each statutory ingredient explicitly (met / not_met / unknown)."
        if enable_ingredient_check
        else "Return an empty ingredients list."
    )

    # Keep each verification batch compact (<= 4 sections and <= 11,500 chars) so
    # requests stay well below free-tier per-request/output token limits
    # without truncating key subsections like BNS 3(5), 309(6), 331(4)-(6), 351(3).
    batches: list[list[dict[str, Any]]] = []
    cur_batch: list[dict[str, Any]] = []
    cur_chars = 0
    for blk in candidate_blocks:
        blk_len = len(blk["text"]) + len(blk["exceptions"]) + 200
        if cur_batch and (len(cur_batch) >= 4 or cur_chars + blk_len > 11500):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(blk)
        cur_chars += blk_len
    if cur_batch:
        batches.append(cur_batch)

    facts_json = json.dumps([f.__dict__ for f in extraction.facts], separators=(",", ":"))
    results: list[VerifiedSection] = []
    for batch in batches:
        user_prompt = (
            f"ACT: {act} (law_type={law_type}, module={module})\n"
            f"{ingredient_note}\n\n"
            f"EXTRACTED FACTS:\n{facts_json}\n\n"
            f"CASE FILE:\n\"\"\"\n{case_text}\n\"\"\"\n\n"
            f"RETRIEVED CANDIDATE SECTIONS:\n{json.dumps(batch, separators=(',', ':'))}"
        )

        payload = llm.generate_json(VERIFICATION_SYSTEM_PROMPT, user_prompt)
        raw_evals = [ev for ev in payload.get("evaluations", []) if isinstance(ev, dict)]
        evaluated_secs = {str(ev.get("section", "")).strip() for ev in raw_evals}
        missing_batch = [blk for blk in batch if blk["section"] not in evaluated_secs]
        if missing_batch and len(missing_batch) < len(batch):
            retry_prompt = (
                f"ACT: {act} (law_type={law_type}, module={module})\n"
                f"{ingredient_note}\n\n"
                f"EXTRACTED FACTS:\n{facts_json}\n\n"
                f"CASE FILE:\n\"\"\"\n{case_text}\n\"\"\"\n\n"
                f"RETRIEVED CANDIDATE SECTIONS:\n{json.dumps(missing_batch, separators=(',', ':'))}"
            )
            retry_payload = llm.generate_json(VERIFICATION_SYSTEM_PROMPT, retry_prompt)
            raw_evals.extend(ev for ev in retry_payload.get("evaluations", []) if isinstance(ev, dict))

        for ev in raw_evals:
            sec_num = str(ev.get("section", "")).strip()
            db_sec = sec_map.get(sec_num)
            status = ev.get("status", "needs_more_information")
            if status not in {"applies", "background", "does_not_apply", "needs_more_information"}:
                status = "needs_more_information"

            ingredients = [
                IngredientStatus(
                    ingredient=str(ing.get("ingredient", "")),
                    status=ing.get("status", "unknown")
                    if ing.get("status") in {"met", "not_met", "unknown"}
                    else "unknown",
                    evidence=str(ing.get("evidence", "")),
                )
                for ing in ev.get("ingredients", [])
            ]

            results.append(
                VerifiedSection(
                    act=act.upper(),
                    law_type=law_type,
                    module=module,
                    section=sec_num,
                    relevant_subsection=str(ev.get("relevant_subsection") or "").strip(),
                    title=db_sec.title if db_sec else "",
                    status=status,
                    supporting_quote=str(ev.get("supporting_quote") or "").strip(),
                    reason=str(ev.get("reason") or "").strip(),
                    section_text=db_sec.text if db_sec else "",
                    exceptions=db_sec.exceptions if db_sec else "",
                    punishment=db_sec.punishment if db_sec else "",
                    is_active=db_sec.is_active if db_sec else True,
                    status_note=db_sec.status_note if db_sec else "",
                    ingredients=ingredients,
                )
            )
    return results
