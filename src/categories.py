"""Category taxonomy aligned with data/sections_all_8_acts.jsonl, auto-tagger, and related seeds."""

from __future__ import annotations

import re

GENERAL_CATEGORY = "general"

CRIMINAL_CATEGORIES: dict[str, str] = {
    "homicide_death": "Homicide and death",
    "hurt_assault": "Hurt and assault",
    "theft_extortion_robbery": "Theft, extortion, robbery",
    "cheating_breach_of_trust": "Cheating and breach of trust",
    "trespass_property_damage": "Trespass and property damage",
    "intimidation_insult": "Intimidation and insult",
    "women_children": "Offences against women and children",
    "documents_forgery": "Documents and forgery",
    "public_order": "Public order and state offences",
    "status_review": "Judicial status review required (e.g. IPC 377, 497)",
    GENERAL_CATEGORY: "General principles (common intention, private defence, abetment, conspiracy, attempt)",
}

CIVIL_CATEGORIES: dict[str, str] = {
    "contracts_damages": "Contracts and damages (Contract Act)",
    "performance_injunctions": "Specific performance and injunctions (Specific Relief Act)",
    "consumer_disputes": "Consumer disputes and unfair trade practices (Consumer Protection Act)",
    "property_tenancy": "Property transfer, sale, mortgage, lease, gift (Transfer of Property Act)",
    "marriage_validity": "Marriage validity, registration, restitution, and nullity",
    "divorce_separation": "Divorce, judicial separation, maintenance, and custody",
}

CATEGORIES: dict[str, str] = {**CRIMINAL_CATEGORIES, **CIVIL_CATEGORIES}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "homicide_death": (
        "murder",
        "culpable homicide",
        "causing death",
        "dowry death",
        "suicide",
        "attempt to murder",
        "negligent act",
        "kill",
        "killed",
        "deceased",
    ),
    "hurt_assault": (
        "hurt",
        "grievous hurt",
        "assault",
        "criminal force",
        "wrongful restraint",
        "wrongful confinement",
        "kidnapping",
        "abduction",
        "acid",
        "beat",
        "beaten",
        "stab",
        "wound",
        "blow",
        "hit",
        "injur",
        "stick",
        "swelling",
    ),
    "theft_extortion_robbery": (
        "theft",
        "movable property",
        "dishonestly",
        "extortion",
        "robbery",
        "dacoity",
        "snatching",
        "stolen property",
        "jewellery",
        "stole",
        "steal",
        "snatch",
        "loot",
        "bicycle",
    ),
    "cheating_breach_of_trust": (
        "cheating",
        "criminal breach of trust",
        "misappropriation",
        "deceive",
        "fraudulent",
        "entrusted",
        "dishonest inducement",
        "impersonation",
        "pocketed",
        "advance",
    ),
    "trespass_property_damage": (
        "trespass",
        "house-trespass",
        "house-breaking",
        "lurking",
        "mischief",
        "arson",
        "fire or explosive",
        "broke into",
        "broke open",
        "break-in",
        "entered house",
        "without permission",
        "damaged",
        "smashed",
        "destroyed",
        "vandal",
    ),
    "intimidation_insult": (
        "criminal intimidation",
        "insult",
        "defamation",
        "annoyance",
        "threaten",
        "threatened",
        "threat",
    ),
    "women_children": (
        "rape",
        "sexual",
        "modesty",
        "cruelty by husband",
        "cruelty",
        "dowry",
        "498a",
        "child",
        "minor",
        "juvenile",
        "stalking",
        "voyeurism",
    ),
    "documents_forgery": (
        "forgery",
        "false document",
        "counterfeit",
        "electronic record",
        "valuable security",
        "seal",
        "currency",
        "signature",
        "forged",
    ),
    "public_order": (
        "unlawful assembly",
        "rioting",
        "affray",
        "public servant",
        "sedition",
        "sovereignty",
        "public tranquility",
        "false evidence",
    ),
    "status_review": (
        "adultery",
        "carnal intercourse",
    ),
    GENERAL_CATEGORY: (
        "common intention",
        "common object",
        "several persons",
        "two or more",
        "acting together",
        "acted together",
        "shared plan",
        "private defence",
        "abetment",
        "abets",
        "criminal conspiracy",
        "attempt to commit",
        "definitions",
        "general explanations",
    ),
    "contracts_damages": (
        "contract",
        "agreement",
        "breach",
        "consideration",
        "void",
        "voidable",
        "indemnity",
        "guarantee",
        "bailment",
        "pledge",
        "agency",
        "compensation for loss",
        "damages",
        "promisor",
        "promisee",
        "advance",
        "non-delivery",
        "refund",
    ),
    "performance_injunctions": (
        "specific performance",
        "injunction",
        "perpetual injunction",
        "mandatory injunction",
        "temporary injunction",
        "rectification",
        "rescission",
        "cancellation of instruments",
        "declaratory decree",
        "possession of immovable",
    ),
    "consumer_disputes": (
        "consumer",
        "defective goods",
        "deficiency in service",
        "unfair trade practice",
        "unfair contract",
        "product liability",
        "e-commerce",
        "redressal commission",
        "warranty",
        "refund",
        "overcharged",
    ),
    "property_tenancy": (
        "transfer of property",
        "sale of immovable",
        "mortgage",
        "lease",
        "tenancy",
        "landlord",
        "tenant",
        "eviction",
        "notice to quit",
        "exchange",
        "gift",
        "actionable claim",
        "sub-lease",
        "sale deed",
    ),
    "marriage_validity": (
        "solemnized",
        "valid marriage",
        "void marriage",
        "voidable marriage",
        "registration of marriage",
        "restitution of conjugal rights",
        "bigamy",
        "sapinda",
        "prohibited relationship",
    ),
    "divorce_separation": (
        "divorce",
        "judicial separation",
        "dissolution of marriage",
        "desertion",
        "adultery",
        "cruelty",
        "mutual consent",
        "maintenance",
        "alimony",
        "custody",
        "husband",
        "wife",
        "spouse",
    ),
}

IPC_STATUS_NOTES: dict[str, str] = {
    "497": "JUDICIAL STATUS NOTE: IPC Section 497 (adultery) was struck down as unconstitutional by the Supreme Court of India in Joseph Shine v. Union of India (2018).",
    "377": "JUDICIAL STATUS NOTE: IPC Section 377 was read down / limited by the Supreme Court of India in Navtej Singh Johar v. Union of India (2018) (consensual acts between adults decriminalised).",
}

BNS_RELATED_SEEDS: dict[str, list[str]] = {
    "303": ["304", "305", "309", "3"],
    "304": ["303", "309", "115"],
    "305": ["303", "309", "329", "330", "331"],
    "308": ["309", "351"],
    "309": ["303", "305", "308", "115", "351"],
    "310": ["309", "303", "115"],
    "316": ["318", "336"],
    "318": ["316", "336", "340"],
    "324": ["329", "326"],
    "329": ["330", "331", "305", "324"],
    "330": ["329", "331", "305"],
    "331": ["329", "330", "305", "309"],
    "351": ["308", "352", "115"],
    "115": ["117", "130", "309", "3"],
    "117": ["115", "118", "109"],
    "103": ["100", "101", "105", "3"],
    "85": ["86", "115", "351"],
}

RELATED_SEEDS_BY_ACT: dict[str, dict[str, list[str]]] = {
    "BNS": BNS_RELATED_SEEDS,
    "IPC": {
        "320": ["325", "326"],
        "323": ["325", "34", "341"],
        "378": ["379", "380", "390", "392"],
        "390": ["392", "378", "323"],
        "405": ["406", "415", "420"],
        "415": ["420", "405", "406", "463", "465"],
        "425": ["426", "427", "430"],
        "441": ["442", "447", "448", "454", "457"],
        "442": ["441", "448", "454", "457"],
        "498A": ["323", "506"],
    },
    "CONTRACT_1872": {
        "17": ["19", "73", "75"],
        "73": ["74", "75", "17"],
    },
    "SPECIFIC_RELIEF_1963": {
        "10": ["16", "20", "38"],
        "38": ["39", "10"],
    },
    "CONSUMER_2019": {
        "35": ["2", "34", "39"],
        "2": ["35", "39"],
    },
    "TPA_1882": {
        "106": ["105", "111"],
        "105": ["106", "107", "111"],
        "54": ["55"],
    },
    "HMA_1955": {
        "13": ["24", "25", "13A", "13B"],
        "24": ["13", "25"],
    },
    "SMA_1954": {
        "28": ["27", "36", "37"],
        "27": ["28", "36", "37"],
    },
}

ACT_DEFAULT_CATEGORY: dict[str, str] = {
    "CONTRACT_1872": "contracts_damages",
    "SPECIFIC_RELIEF_1963": "performance_injunctions",
    "CONSUMER_2019": "consumer_disputes",
    "TPA_1882": "property_tenancy",
    "HMA_1955": "divorce_separation",
    "SMA_1954": "divorce_separation",
}

# Precompiled single-pass regex matchers per category: reduces ~160 scans/section to ~11 DFA scans.
_CATEGORY_BOUNDARY_RE: dict[str, re.Pattern[str]] = {
    cat: re.compile(
        r"\b(?:" + "|".join(re.escape(kw) for kw in sorted(kws, key=len, reverse=True)) + r")",
        re.IGNORECASE,
    )
    for cat, kws in CATEGORY_KEYWORDS.items()
}
_CATEGORY_SUBSTR_RE: dict[str, re.Pattern[str]] = {
    cat: re.compile(
        "|".join(re.escape(kw) for kw in sorted(kws, key=len, reverse=True)),
        re.IGNORECASE,
    )
    for cat, kws in CATEGORY_KEYWORDS.items()
}


def assign_categories(
    title: str,
    text: str,
    chapter: str = "",
    *,
    act: str = "",
    law_type: str = "criminal",
) -> list[str]:
    """Assign one or more category tags to a statute section in one compiled regex pass per category."""
    act_upper = act.upper()
    haystack = f"{chapter} {title} {text}"
    if act_upper in ACT_DEFAULT_CATEGORY:
        base = ACT_DEFAULT_CATEGORY[act_upper]
        matched = [base]
        for cat in CIVIL_CATEGORIES:
            if cat == base:
                continue
            if _CATEGORY_BOUNDARY_RE[cat].search(haystack):
                matched.append(cat)
        return matched

    matched = []
    search_pool = CIVIL_CATEGORIES if law_type == "civil" else CRIMINAL_CATEGORIES
    for category in search_pool:
        if _CATEGORY_BOUNDARY_RE[category].search(haystack):
            matched.append(category)
    return matched or (["contracts_damages"] if law_type == "civil" else ["public_order"])


def predict_fact_categories(fact_description: str, *, fact_domain: str = "criminal") -> list[str]:
    """
    Predict candidate categories for an extracted case fact using precompiled keyword DFAs.
    The caller always adds `GENERAL_CATEGORY` (for criminal) + a global search fallback.
    """
    pool = CRIMINAL_CATEGORIES if fact_domain == "criminal" else CIVIL_CATEGORIES
    scores: list[tuple[int, str]] = []
    for category in pool:
        if category == GENERAL_CATEGORY:
            continue
        hits = len({m.group(0).lower() for m in _CATEGORY_SUBSTR_RE[category].finditer(fact_description)})
        if hits > 0:
            scores.append((hits, category))
    scores.sort(reverse=True)
    return [cat for _, cat in scores[:3]]
