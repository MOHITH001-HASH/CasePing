"""Step 2: Extract summary, parties, dates, relief sought, law domains, and atomic facts."""

from __future__ import annotations

from src.categories import CATEGORIES, predict_fact_categories
from src.llm.client import LLMClient
from src.models import CaseExtraction, ExtractedFact, FamilyMetadata

EXTRACTION_SYSTEM_PROMPT = f"""You are a careful legal intake assistant for Indian criminal, civil, and family cases.
Read the case file and extract ONLY facts explicitly stated in the text.
Return valid JSON matching this schema:
{{
  "summary": "Brief factual summary (people, dates, places, core events)",
  "people": ["name or role"],
  "dates": ["YYYY-MM-DD or text date found"],
  "places": ["location"],
  "keywords": ["main legal and factual keywords found in the case file"],
  "relief_sought": ["e.g. FIR/prosecution, damages, specific performance, refund, divorce"],
  "law_domains": ["one or more of: 'criminal', 'civil', 'family'"],
  "civil_domains": ["zero or more of: 'contract', 'specific_relief', 'consumer', 'property'"],
  "offence_date_start": "YYYY-MM-DD if criminal offence date is known, else null",
  "offence_date_end": "YYYY-MM-DD if continuing criminal offence, else null",
  "event_date": "YYYY-MM-DD of main civil contract/dispute if known, else null",
  "date_unclear": true/false,
  "family_metadata": {{
    "is_family_matter": true/false,
    "marriage_type": "EXPLICITly stated marriage type (e.g. 'religious', 'civil_registration', 'interfaith'), else null",
    "religion": "EXPLICITLY stated religion (e.g. 'hindu', 'buddhist', 'jain', 'sikh', 'muslim', 'christian', 'parsi'), else null",
    "state": "EXPLICITLY stated Indian state, else null",
    "marriage_date": "YYYY-MM-DD or text date if stated, else null",
    "grounds": ["e.g. cruelty, desertion, adultery, mutual consent"],
    "cruelty_alleged": true/false
  }},
  "facts": [
    {{
      "fact_id": "F1",
      "description": "One atomic factual allegation",
      "quote": "EXACT verbatim substring copied from the case file supporting this fact",
      "fact_domain": "criminal" | "civil" | "family",
      "keywords": ["key legal/factual terms for this fact"],
      "predicted_categories": ["one or more keys from: {list(CATEGORIES.keys())}"]
    }}
  ]
}}
Strict rules:
- Never guess religion or marriage type from a person's name. Leave null unless explicitly written.
- Preserve pronouns and roles strictly as written in the case file (double-check who 'him', 'her', and 'they' refer to—never change 'beat him' to 'assaulted her').
- Do NOT add "civil" to law_domains solely because a criminal mischief/trespass file mentions property damage; add "civil" only for contract, specific relief, consumer, or property-transfer/tenancy disputes.
- For dates like "From August 2024 onwards", set offence_date_start to "2024-08-01" and date_unclear to false (do NOT mark clear month-year onwards dates as unclear).
- If a family/divorce case mentions dowry demands or physical/mental cruelty against a spouse, set family_metadata.cruelty_alleged to true and include "criminal" in law_domains.
- Split mixed cases (e.g. breach of contract + possible dishonest intention, or divorce + cruelty, or multiple people acting together with common intention) into separate atomic facts marked with their respective fact_domain.
- Copy "quote" verbatim from the case file. Do NOT paraphrase or invent quotes.
- If the offence or dispute date is missing or ambiguous, set date_unclear to true.
"""


def extract_case_facts(case_text: str, llm: LLMClient) -> CaseExtraction:
    """Use the LLM to extract structured facts, law domains, family metadata, and dates."""
    payload = llm.generate_json(
        EXTRACTION_SYSTEM_PROMPT,
        f"CASE FILE:\n\"\"\"\n{case_text}\n\"\"\"",
    )

    facts: list[ExtractedFact] = []
    for idx, raw_fact in enumerate(payload.get("facts", []), start=1):
        if not isinstance(raw_fact, dict):
            continue
        desc = str(raw_fact.get("description", "")).strip()
        quote = str(raw_fact.get("quote", "")).strip()
        f_domain = str(raw_fact.get("fact_domain", "criminal")).strip().lower()
        if f_domain not in {"criminal", "civil", "family"}:
            f_domain = "criminal"
        cats = [c for c in raw_fact.get("predicted_categories", []) if c in CATEGORIES]
        if not cats and desc:
            cats = predict_fact_categories(desc, fact_domain=f_domain)
        facts.append(
            ExtractedFact(
                fact_id=str(raw_fact.get("fact_id") or f"F{idx}"),
                description=desc,
                quote=quote,
                fact_domain=f_domain,  # type: ignore[arg-type]
                keywords=[str(k).strip() for k in raw_fact.get("keywords", []) if str(k).strip()],
                predicted_categories=cats,
            )
        )

    raw_fam = payload.get("family_metadata") or {}
    family_meta = FamilyMetadata(
        is_family_matter=bool(raw_fam.get("is_family_matter", False)),
        marriage_type=raw_fam.get("marriage_type"),
        religion=raw_fam.get("religion"),
        state=raw_fam.get("state"),
        marriage_date=raw_fam.get("marriage_date"),
        grounds=[str(g) for g in raw_fam.get("grounds", [])],
        cruelty_alleged=bool(raw_fam.get("cruelty_alleged", False)),
    )

    raw_domains = [
        d for d in payload.get("law_domains", []) if d in {"criminal", "civil", "family"}
    ]

    return CaseExtraction(
        summary=str(payload.get("summary", "")).strip(),
        people=[str(p) for p in payload.get("people", [])],
        dates=[str(d) for d in payload.get("dates", [])],
        places=[str(p) for p in payload.get("places", [])],
        keywords=[str(k).strip() for k in payload.get("keywords", []) if str(k).strip()],
        relief_sought=[str(r) for r in payload.get("relief_sought", [])],
        law_domains=raw_domains,  # type: ignore[arg-type]
        offence_date_start=payload.get("offence_date_start"),
        offence_date_end=payload.get("offence_date_end"),
        event_date=payload.get("event_date"),
        date_unclear=bool(payload.get("date_unclear", False)),
        civil_domains=[str(c) for c in payload.get("civil_domains", [])],
        family_metadata=family_meta,
        facts=facts,
    )
