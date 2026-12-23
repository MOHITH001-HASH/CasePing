"""Deterministic statute selection across criminal, civil, and family law (code decides)."""

from __future__ import annotations

import re
from datetime import date, datetime

from src.config import (
    BNS_EFFECTIVE_DATE,
    CONSUMER_PROTECTION_EFFECTIVE_DATE,
    SPECIFIC_RELIEF_AMENDMENT_DATE,
    STATUTE_REGISTRY,
)
from src.models import CaseExtraction, FamilyMetadata, LawSelectionResult, SelectedActPlan

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %Y",
    "%b %Y",
)

_TEXT_ONWARDS_DATE_RE = re.compile(
    r"(?i)(?:from|since|on\s+or\s+after|beginning|starting)\s+"
    r"((?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})"
    r"(?:\s+onwards)?"
)
_TEXT_FULL_DATE_RE = re.compile(
    r"(?i)\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b"
)

_HMA_RELIGIONS = {"hindu", "buddhist", "jain", "sikh"}
_UNCOVERED_FAMILY_RELIGIONS = {"muslim", "christian", "parsi", "jewish"}


def parse_flexible_date(raw: str | None) -> date | None:
    """Parse common ISO, Indian/narrative full dates, and Month YYYY strings into a `date`."""
    parsed, _ = parse_flexible_date_with_meta(raw)
    return parsed


def parse_flexible_date_with_meta(raw: str | None) -> tuple[date | None, bool]:
    """Return (parsed_date, assumed_first_of_month) so Month-YYYY assumptions are surfaced."""
    if not raw or not isinstance(raw, str):
        return None, False
    cleaned = re.sub(r"\s+", " ", raw.strip())
    cleaned = re.sub(r"^(?:from|since|on|around)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+onwards$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt).date()
            assumed_first = fmt in {"%B %Y", "%b %Y"}
            return dt, assumed_first
        except ValueError:
            continue
    return None, False


def extract_date_from_text_fallback(case_text: str) -> tuple[str | None, str | None]:
    """
    Extract an explicit offence/event date phrase directly from case text when LLM misses it.
    Returns (iso_date, assumption_note).
    """
    if not case_text:
        return None, None
    m_onwards = _TEXT_ONWARDS_DATE_RE.search(case_text)
    if m_onwards:
        raw_phrase = m_onwards.group(1).strip()
        parsed, assumed_first = parse_flexible_date_with_meta(raw_phrase)
        if parsed:
            note = (
                f"assumed first of month ({parsed.isoformat()}) from '{raw_phrase}'"
                if assumed_first
                else None
            )
            return parsed.isoformat(), note
    all_full = _TEXT_FULL_DATE_RE.findall(case_text)
    if all_full:
        parsed_dates = [d for d in (parse_flexible_date(raw) for raw in all_full) if d]
        if parsed_dates:
            return max(parsed_dates).isoformat(), None
    return None, None


def select_criminal_act(
    offence_date_start: str | None,
    offence_date_end: str | None = None,
    *,
    date_unclear: bool = False,
) -> tuple[SelectedActPlan | None, str | None]:
    """
    Pick IPC vs. BNS deterministically from the offence date(s).
    Returns (SelectedActPlan or None, optional human_review_reason).
    """
    if date_unclear:
        return None, "Criminal offence date marked unclear; human review required before choosing IPC or BNS."

    start = parse_flexible_date(offence_date_start)
    end = parse_flexible_date(offence_date_end) if offence_date_end else start

    if start is None:
        return None, "Missing or unparseable criminal offence date; human review required."

    if end is None:
        end = start

    if end < start:
        return (
            None,
            f"Invalid criminal offence date range ({start.isoformat()} to {end.isoformat()}); human review required.",
        )

    if start < BNS_EFFECTIVE_DATE <= end:
        reason = (
            f"Continuing criminal offence spans 1 July 2024 ({start.isoformat()} to {end.isoformat()}); "
            "defaulting to BNS for review, but IPC vs BNS applicability must be verified by a lawyer."
        )
        return (
            SelectedActPlan(
                act="BNS",
                law_type="criminal",
                module="criminal",
                needs_human_review=True,
                reason=reason,
            ),
            reason,
        )

    if end < BNS_EFFECTIVE_DATE:
        return (
            SelectedActPlan(
                act="IPC",
                law_type="criminal",
                module="criminal",
                needs_human_review=False,
                reason=f"Offence date {start.isoformat()} is before 2024-07-01; IPC applies.",
            ),
            None,
        )

    return (
        SelectedActPlan(
            act="BNS",
            law_type="criminal",
            module="criminal",
            needs_human_review=False,
            reason=f"Offence date {start.isoformat()} is on or after 2024-07-01; BNS applies.",
        ),
        None,
    )


def select_family_act(
    family: FamilyMetadata,
) -> tuple[SelectedActPlan | None, list[str], list[str]]:
    """
    Pick Hindu Marriage Act 1955 vs Special Marriage Act 1954 deterministically.
    Never guesses religion or marriage type from party names.
    Returns (SelectedActPlan or None, missing_info_questions, review_reasons).
    """
    missing: list[str] = []
    reviews: list[str] = []

    if not family.marriage_type and not family.religion:
        missing.append(
            "Family law requires marriage type (religious vs. civil registration / interfaith) "
            "and religion where relevant. Please confirm — CasePing will not guess from names."
        )
    if not family.state:
        missing.append("Please confirm the State where the parties reside / married (Uttarakhand has its own code).")
    if not family.marriage_date:
        missing.append("Please provide the date of marriage.")
    if not family.grounds:
        missing.append("Please specify the grounds or relief sought (e.g., cruelty, desertion, mutual consent).")

    if family.state and "uttarakhand" in family.state.lower():
        reviews.append(
            "State is Uttarakhand, which has its own Uniform Civil Code; verify local code applicability before relying on central Acts."
        )

    m_type = (family.marriage_type or "").strip().lower()
    rel = (family.religion or "").strip().lower()

    if m_type in {"civil", "civil_registration", "court", "special", "interfaith", "sma"}:
        plan = SelectedActPlan(
            act="SMA_1954",
            law_type="civil",
            module="family",
            needs_human_review=bool(reviews),
            reason="Civil registration / interfaith marriage falls under the Special Marriage Act, 1954.",
            warnings=list(reviews),
        )
        return plan, missing, reviews

    if rel in _HMA_RELIGIONS or m_type in {"hindu", "buddhist", "jain", "sikh", "hma"}:
        plan = SelectedActPlan(
            act="HMA_1955",
            law_type="civil",
            module="family",
            needs_human_review=bool(reviews),
            reason=f"Religion/marriage type ('{rel or m_type}') falls under the Hindu Marriage Act, 1955.",
            warnings=list(reviews),
        )
        return plan, missing, reviews

    if rel in _UNCOVERED_FAMILY_RELIGIONS:
        reviews.append(
            f"Religion '{rel}' is outside the current version (Divorce Act 1869, Parsi, and Muslim personal laws are not covered yet)."
        )
        return None, missing, reviews

    if missing:
        reviews.append("Family Act selection paused until missing marriage/religion details are supplied.")
    return None, missing, reviews


def select_civil_acts(
    civil_domains: list[str],
    event_date: str | None = None,
) -> tuple[list[SelectedActPlan], list[str]]:
    """Select applicable civil Acts and apply amendment/commencement date warnings."""
    plans: list[SelectedActPlan] = []
    reviews: list[str] = []
    parsed_date = parse_flexible_date(event_date)

    domain_map = {
        "contract": "CONTRACT_1872",
        "contracts_damages": "CONTRACT_1872",
        "specific_relief": "SPECIFIC_RELIEF_1963",
        "performance_injunctions": "SPECIFIC_RELIEF_1963",
        "consumer": "CONSUMER_2019",
        "consumer_disputes": "CONSUMER_2019",
        "property": "TPA_1882",
        "property_tenancy": "TPA_1882",
    }

    chosen_acts: list[str] = []
    for d in civil_domains:
        act = domain_map.get(d.strip().lower())
        if act and act not in chosen_acts:
            chosen_acts.append(act)

    for act in chosen_acts:
        warnings: list[str] = []
        needs_review = False

        if act == "SPECIFIC_RELIEF_1963" and parsed_date and parsed_date < SPECIFIC_RELIEF_AMENDMENT_DATE:
            msg = (
                f"Contract/dispute date {parsed_date.isoformat()} predates the 1 October 2018 "
                "Specific Relief Amendment; flag older contract for lawyer review."
            )
            warnings.append(msg)
            reviews.append(msg)
            needs_review = True

        if act == "CONSUMER_2019" and parsed_date and parsed_date < CONSUMER_PROTECTION_EFFECTIVE_DATE:
            msg = (
                f"Dispute date {parsed_date.isoformat()} predates 20 July 2020 "
                "(Consumer Protection Act, 2019 commencement; earlier disputes fell under the 1986 Act)."
            )
            warnings.append(msg)
            reviews.append(msg)
            needs_review = True

        plans.append(
            SelectedActPlan(
                act=act,
                law_type="civil",
                module="civil",
                needs_human_review=needs_review,
                reason=f"Civil domain matched '{STATUTE_REGISTRY[act]['title']}'.",
                warnings=warnings,
            )
        )

    return plans, reviews


def select_laws_for_case(
    extraction: CaseExtraction,
    *,
    custom_act: str | None = None,
    case_text: str = "",
) -> LawSelectionResult:
    """
    Step 3 orchestrator: mark law types and pick governing criminal, civil, and family Acts.
    """
    if custom_act:
        act_upper = custom_act.upper()
        reg = STATUTE_REGISTRY.get(act_upper, {"law_type": "criminal"})
        law_type = "civil" if reg["law_type"] == "civil" else "criminal"
        module = "family" if act_upper in {"HMA_1955", "SMA_1954"} else law_type
        return LawSelectionResult(
            selected_acts=[
                SelectedActPlan(
                    act=act_upper,
                    law_type=law_type,  # type: ignore[arg-type]
                    module=module,  # type: ignore[arg-type]
                    needs_human_review=False,
                    reason=f"Using explicitly configured statute '{act_upper}'.",
                )
            ],
            needs_human_review=False,
            offence_date_start=extraction.offence_date_start,
            offence_date_end=extraction.offence_date_end,
            civil_disclaimer_required=(law_type == "civil"),
        )

    plans: list[SelectedActPlan] = []
    review_reasons: list[str] = []
    missing_questions: list[str] = []

    domains = set(extraction.law_domains)
    if not domains:
        # Infer from extracted facts if law_domains was omitted
        domains = {f.fact_domain for f in extraction.facts} or {"criminal"}

    # Deterministic check: if dowry/matrimonial cruelty appears in text, mark cruelty_alleged
    lower_text = case_text.lower()
    if any(kw in lower_text for kw in ("dowry", "cruelty", "harassed", "498a", "bns 85")):
        if extraction.family_metadata.is_family_matter or "family" in domains:
            extraction.family_metadata.cruelty_alleged = True

    # 1. Criminal selection (also triggered if family file alleges cruelty BNS 85 / IPC 498A)
    if "criminal" in domains or extraction.family_metadata.cruelty_alleged:
        start_date = extraction.offence_date_start or extraction.event_date
        date_unclear = extraction.date_unclear
        assumption_note: str | None = None

        # Detect if LLM already turned a Month-YYYY phrase into YYYY-MM-01
        if start_date:
            _, llm_assumed = parse_flexible_date_with_meta(start_date)
            if llm_assumed:
                assumption_note = f"assumed first of month ({start_date}) from '{start_date}'"
            else:
                fb_date, fb_note = extract_date_from_text_fallback(case_text)
                if fb_date == start_date and fb_note:
                    assumption_note = fb_note

        # Code fallback: never treat an explicit date like "From August 2024 onwards" as missing
        if not start_date or date_unclear:
            fallback_date, fb_note = extract_date_from_text_fallback(case_text)
            if fallback_date:
                start_date = fallback_date
                date_unclear = False
                assumption_note = fb_note

        crim_plan, crim_reason = select_criminal_act(
            start_date,
            extraction.offence_date_end,
            date_unclear=date_unclear,
        )
        if crim_plan is not None:
            if assumption_note:
                crim_plan.reason = f"{crim_plan.reason} ({assumption_note})"
                crim_plan.warnings.append(f"Date note: {assumption_note}.")
            if crim_plan.needs_human_review:
                missing_questions.append(
                    "Continuing offence spans 1 July 2024: confirm the exact date(s) on which each alleged criminal act occurred to verify IPC vs BNS applicability."
                )
            plans.append(crim_plan)
        if crim_reason:
            review_reasons.append(crim_reason)

    # 2. Civil selection (contracts, specific relief, consumer, property)
    if "civil" in domains:
        civ_domains = list(extraction.civil_domains)
        if not civ_domains:
            for f in extraction.facts:
                if f.fact_domain == "civil":
                    civ_domains.extend(f.predicted_categories)
        # Only route to TPA_1882 for actual property-transfer/tenancy facts (not generic property damage)
        if any(k in lower_text for k in ("lease", "tenant", "landlord", "tenancy", "notice to quit", "mortgage", "sale deed", "sale of immovable", "gift", "exchange")):
            if "property" not in civ_domains:
                civ_domains.append("property")
        if any(k in lower_text for k in ("specific performance", "injunction")):
            if "specific_relief" not in civ_domains:
                civ_domains.append("specific_relief")
        if any(k in lower_text for k in ("consumer", "defective goods", "deficiency in service", "redressal commission")):
            if "consumer" not in civ_domains:
                civ_domains.append("consumer")
        if any(k in lower_text for k in ("breach of contract", "earnest money", "advance", "compensation", "agreement")) and not any(
            k in civ_domains for k in ("property", "specific_relief", "consumer", "contract")
        ):
            civ_domains.append("contract")

        # Filter out 'property' if the case only mentions physical damage/trespass with no transfer/lease
        has_transfer_terms = any(
            k in lower_text
            for k in ("lease", "tenant", "landlord", "tenancy", "notice to quit", "mortgage", "sale deed", "sale of immovable", "residential plot", "purchase", "gift", "exchange")
        )
        if "property" in civ_domains and not has_transfer_terms:
            civ_domains = [d for d in civ_domains if d != "property"]

        civ_plans, civ_reviews = select_civil_acts(
            civ_domains,
            event_date=extraction.event_date or extraction.offence_date_start,
        )
        plans.extend(civ_plans)
        review_reasons.extend(civ_reviews)

        if not civ_plans and any(
            k in lower_text for k in ("damage to property", "smashed", "damaged", "damages", "destroyed")
        ):
            review_reasons.append(
                "Civil damages for tortious / physical property harm are not covered by the loaded civil statutes "
                "(Contract, Specific Relief, Consumer Protection, Transfer of Property)."
            )

    # 3. Family selection (kept as its own civil module)
    if "family" in domains or extraction.family_metadata.is_family_matter:
        fam_plan, fam_missing, fam_reviews = select_family_act(extraction.family_metadata)
        missing_questions.extend(fam_missing)
        review_reasons.extend(fam_reviews)
        # Only search the family Act once we actually know which Act applies (never guess from names)
        if fam_plan is not None and not fam_missing:
            plans.append(fam_plan)

    # 4. External / unloaded statute flags so notes never stay silent when cases touch uncovered Acts
    plan_by_act = {p.act: p for p in plans}
    if "TPA_1882" in plan_by_act and any(k in lower_text for k in ("kolkata", "west bengal")) and any(
        k in lower_text for k in ("lease", "tenant", "tenancy", "rent")
    ):
        plan_by_act["TPA_1882"].warnings.append(
            "Related law not loaded: State rent-control legislation (e.g. West Bengal Premises Tenancy Act, 1997 for Kolkata premises) may override TPA Section 106."
        )
    if (extraction.family_metadata.cruelty_alleged or "dowry" in lower_text) and ("family" in domains or "BNS" in plan_by_act or "IPC" in plan_by_act):
        target = plan_by_act.get("BNS") or plan_by_act.get("IPC") or plan_by_act.get("HMA_1955")
        if target is not None:
            target.warnings.append(
                "Related laws not loaded: Dowry Prohibition Act, 1961 and Protection of Women from Domestic Violence Act, 2005 are outside the loaded 8-Act corpus."
            )
    if "CONTRACT_1872" in plan_by_act and any(
        k in lower_text for k in ("deliver", "delivery", "goods", "panels", "wholesaler", "stock", "machinery")
    ):
        plan_by_act["CONTRACT_1872"].warnings.append(
            "Related law not loaded: Sale of Goods Act, 1930 may also apply to agreements for sale/delivery of movable goods."
        )
    if "SPECIFIC_RELIEF_1963" in plan_by_act and any(
        k in lower_text for k in ("immovable", "plot", "sale deed", "registered")
    ):
        plan_by_act["SPECIFIC_RELIEF_1963"].warnings.append(
            "Related laws not loaded: Registration Act, 1908 (e.g. ss. 17, 49) and Limitation Act, 1963 are outside the loaded 8-Act corpus."
        )

    has_civil = any(p.law_type == "civil" for p in plans) or ("civil" in domains) or ("family" in domains)
    needs_review = bool(review_reasons or missing_questions or any(p.needs_human_review for p in plans))

    return LawSelectionResult(
        selected_acts=plans,
        needs_human_review=needs_review,
        review_reasons=review_reasons,
        missing_info_questions=missing_questions,
        offence_date_start=extraction.offence_date_start,
        offence_date_end=extraction.offence_date_end,
        civil_disclaimer_required=has_civil,
    )
