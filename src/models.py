"""Canonical data models across criminal, civil, and family law workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

LawType = Literal["criminal", "civil"]


@dataclass
class LawSection:
    """Single normalized statutory section record (stored once, tagged with categories)."""

    act: str
    section: str
    title: str
    text: str
    law_type: LawType = "criminal"
    exceptions: str = ""
    punishment: str = ""
    chapter: str = ""
    effective_from: str | None = None
    effective_to: str | None = None
    is_active: bool = True
    status_note: str = ""
    categories: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LawSection:
        raw_type = str(data.get("law_type") or "criminal").strip().lower()
        law_type: LawType = "civil" if raw_type == "civil" else "criminal"
        return cls(
            act=str(data["act"]).strip().upper(),
            section=str(data["section"]).strip(),
            title=str(data.get("title") or "").strip(),
            text=str(data.get("text") or "").strip(),
            law_type=law_type,
            exceptions=str(data.get("exceptions") or "").strip(),
            punishment=str(data.get("punishment") or "").strip(),
            chapter=str(data.get("chapter") or "").strip(),
            effective_from=data.get("effective_from"),
            effective_to=data.get("effective_to"),
            is_active=bool(True if data.get("is_active") is None else data.get("is_active")),
            status_note=str(data.get("status_note") or "").strip(),
            categories=list(data.get("categories") or []),
            related=[str(r).strip() for r in (data.get("related") or [])],
        )


@dataclass
class LawChunk:
    """Indexable chunk derived from a LawSection (1 chunk/section unless split by sub-section)."""

    chunk_id: str
    act: str
    law_type: LawType
    parent_section: str
    subsection_label: str
    title: str
    text: str
    categories: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)


@dataclass
class FamilyMetadata:
    """Metadata required before selecting a family-law statute (never guessed from names)."""

    is_family_matter: bool = False
    marriage_type: str | None = None  # e.g. "religious", "civil_registration", "interfaith"
    religion: str | None = None  # e.g. "hindu", "buddhist", "jain", "sikh", "christian", "muslim", "parsi"
    state: str | None = None
    marriage_date: str | None = None
    grounds: list[str] = field(default_factory=list)
    cruelty_alleged: bool = False


@dataclass
class SelectedActPlan:
    """One governing Act selected by deterministic code rules for this case."""

    act: str
    law_type: LawType
    module: Literal["criminal", "civil", "family"]
    needs_human_review: bool
    reason: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class LawSelectionResult:
    """Full deterministic statute-selection decision (supports criminal + civil + family mixes)."""

    selected_acts: list[SelectedActPlan] = field(default_factory=list)
    needs_human_review: bool = False
    review_reasons: list[str] = field(default_factory=list)
    missing_info_questions: list[str] = field(default_factory=list)
    offence_date_start: str | None = None
    offence_date_end: str | None = None
    civil_disclaimer_required: bool = False

    @property
    def primary_act(self) -> str | None:
        return self.selected_acts[0].act if self.selected_acts else None


@dataclass
class ExtractedFact:
    """Atomic factual allegation extracted from the case file with verbatim supporting quote."""

    fact_id: str
    description: str
    quote: str
    fact_domain: Literal["criminal", "civil", "family"] = "criminal"
    keywords: list[str] = field(default_factory=list)
    predicted_categories: list[str] = field(default_factory=list)


@dataclass
class CaseExtraction:
    """Structured case summary, keywords, domain classification, and extracted facts from Step 2."""

    summary: str
    people: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    places: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    relief_sought: list[str] = field(default_factory=list)
    law_domains: list[Literal["criminal", "civil", "family"]] = field(default_factory=list)
    offence_date_start: str | None = None
    offence_date_end: str | None = None
    event_date: str | None = None
    date_unclear: bool = False
    civil_domains: list[str] = field(default_factory=list)
    family_metadata: FamilyMetadata = field(default_factory=FamilyMetadata)
    facts: list[ExtractedFact] = field(default_factory=list)


@dataclass
class RetrievalCandidate:
    """Candidate section surfaced by hybrid search + reranker + related-section graph."""

    act: str
    law_type: LawType
    section: str
    title: str
    score: float
    source_paths: list[str] = field(default_factory=list)
    matched_fact_ids: list[str] = field(default_factory=list)


@dataclass
class IngredientStatus:
    """Check of a single statutory ingredient against case facts."""

    ingredient: str
    status: Literal["met", "not_met", "unknown"]
    evidence: str = ""


@dataclass
class VerifiedSection:
    """Verified candidate returned by Step 6 & validated by Step 7 code guardrails."""

    act: str
    law_type: LawType
    section: str
    title: str
    status: Literal["applies", "background", "does_not_apply", "needs_more_information"]
    supporting_quote: str
    reason: str
    section_text: str
    relevant_subsection: str = ""
    module: Literal["criminal", "civil", "family"] = "criminal"
    exceptions: str = ""
    punishment: str = ""
    is_active: bool = True
    status_note: str = ""
    ingredients: list[IngredientStatus] = field(default_factory=list)
    equivalent_other_act: list[dict[str, str]] = field(default_factory=list)
    quote_verified: bool = False
    guardrail_notes: list[str] = field(default_factory=list)


@dataclass
class CaseNote:
    """Final output payload rendered to PDF and returned by the pipeline."""

    case_id: str
    disclaimer: str
    civil_disclaimer: str | None
    law_selection: LawSelectionResult
    extraction: CaseExtraction
    verified_sections: list[VerifiedSection]
    rejected_or_flagged: list[dict[str, Any]] = field(default_factory=list)
