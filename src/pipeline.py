"""End-to-end 8-step CasePing pipeline orchestrator (criminal, civil, family, and mixed cases)."""

from __future__ import annotations

from collections import deque

from src.config import Settings
from src.guardrails import apply_guardrails
from src.law_selector import select_laws_for_case
from src.llm.client import LLMClient
from src.llm.extractor import extract_case_facts
from src.llm.verifier import verify_candidates
from src.models import CaseNote, ExtractedFact, RetrievalCandidate, SelectedActPlan, VerifiedSection
from src.retrieval.graph_expand import merge_and_expand_related
from src.retrieval.hybrid import retrieve_for_fact
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore
from src.storage.vector_store import VectorSearchBackend

LAWYER_REVIEW_DISCLAIMER = (
    "FOR LAWYER REVIEW ONLY — NOT LEGAL ADVICE. "
    "All suggested sections, quotes, and mappings must be independently verified against official statutes."
)

CIVIL_LIMITATION_DISCLAIMER = (
    "LIMITATION & PROCEDURE NOT CHECKED: Limitation Act timelines and Code of Civil Procedure (CPC) "
    "requirements are outside CasePing v1. A matching civil section does not guarantee a claim can still be filed."
)


class _AhoCorasickMatcher:
    """Single-pass O(|text| + matches) multi-pattern automaton replacing repeated linear `in` scans."""

    def __init__(self, patterns: tuple[str, ...]) -> None:
        self._goto: list[dict[str, int]] = [{}]
        self._fail: list[int] = [0]
        self._out: list[list[str]] = [[]]

        for pat in patterns:
            state = 0
            for ch in pat:
                nxt = self._goto[state].get(ch)
                if nxt is None:
                    nxt = len(self._goto)
                    self._goto[state][ch] = nxt
                    self._goto.append({})
                    self._fail.append(0)
                    self._out.append([])
                state = nxt
            self._out[state].append(pat)

        queue: deque[int] = deque()
        for ch, nxt in self._goto[0].items():
            self._fail[nxt] = 0
            queue.append(nxt)

        while queue:
            r = queue.popleft()
            for ch, s in self._goto[r].items():
                queue.append(s)
                f = self._fail[r]
                while f and ch not in self._goto[f]:
                    f = self._fail[f]
                self._fail[s] = self._goto[f].get(ch, 0)
                if self._out[self._fail[s]]:
                    self._out[s].extend(self._out[self._fail[s]])

    def find_all(self, text: str) -> set[str]:
        found: set[str] = set()
        state = 0
        goto = self._goto
        fail = self._fail
        out = self._out
        for ch in text:
            while state and ch not in goto[state]:
                state = fail[state]
            state = goto[state].get(ch, 0)
            if out[state]:
                found.update(out[state])
        return found


_CUE_RULES: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]], ...] = (
    ("CONTRACT_1872", ("compensation", "damages", "breach", "refund", "non-delivery"), (("73", "rule:civil_compensation_claim"), ("75", "rule:rescission_compensation"))),
    ("CONTRACT_1872", ("fraud", "forged", "false", "deceiv", "misrepresent"), (("17", "rule:civil_fraud_claim"), ("19", "rule:voidable_fraud"))),
    ("BNS", ("dowry", "cruelty", "matrimonial", "harassed"), (("85", "rule:matrimonial_cruelty"), ("86", "rule:cruelty_definition"))),
    ("BNS", ("two men", "both men", "acted together", "acting together", "shared plan", "common intention"), (("3", "rule:common_intention"),)),
    ("BNS", ("broke open", "break-in", "broke into", "house-breaking", "without permission"), (("329", "rule:trespass"), ("331", "rule:house_breaking"))),
    ("BNS", ("beat", "beaten", "wooden stick", "swelling", "hurt", "assault", "wound"), (("115", "rule:hurt"),)),
    ("BNS", ("stole", "stolen", "theft", "jewellery"), (("303", "rule:theft"), ("305", "rule:theft_in_dwelling"))),
    ("BNS", ("threaten", "threatened", "threat to", "intimidat"), (("351", "rule:criminal_intimidation"),)),
    ("BNS", ("forged", "forgery", "false document"), (("336", "rule:forgery"), ("340", "rule:using_forged_document"))),
    ("BNS", ("entrusted", "safe custody", "misappropriated", "pocketed", "breach of trust"), (("316", "rule:criminal_breach_of_trust"),)),
    ("CONSUMER_2019", ("consumer complaint", "consumer protection", "district commission", "redressal commission", "defective", "deficient", "deficiency in service"), (("35", "rule:consumer_complaint"), ("2", "rule:consumer_definitions"), ("34", "rule:consumer_jurisdiction"), ("39", "rule:consumer_reliefs"))),
    ("SPECIFIC_RELIEF_1963", ("specific performance",), (("10", "rule:specific_performance"), ("14", "rule:contracts_not_enforceable"), ("16", "rule:personal_bars"), ("20", "rule:substituted_performance"))),
    ("SPECIFIC_RELIEF_1963", ("perpetual injunction", "injunction"), (("38", "rule:perpetual_injunction"),)),
    ("TPA_1882", ("lease", "tenancy", "month-to-month", "notice to quit"), (("105", "rule:lease_defined"), ("106", "rule:lease_notice"))),
    ("TPA_1882", ("sale deed", "immovable", "purchase"), (("54", "rule:sale_of_immovable"), ("55", "rule:buyer_seller_liabilities"))),
    ("HMA_1955", ("cruelty", "divorce"), (("13", "rule:divorce_cruelty"),)),
    ("HMA_1955", ("maintenance", "pendente lite"), (("24", "rule:interim_maintenance"),)),
    ("SMA_1954", ("mutual consent", "mutually agreed"), (("28", "rule:mutual_consent_divorce"), ("29", "rule:one_year_bar"))),
    ("IPC", ("dowry", "cruelty", "matrimonial", "harassed"), (("498A", "rule:matrimonial_cruelty"),)),
    ("IPC", ("two men", "both men", "acted together", "acting together", "shared plan", "common intention"), (("34", "rule:common_intention"),)),
    ("IPC", ("fracture", "grievous hurt"), (("320", "rule:grievous_hurt"), ("325", "rule:punishment_grievous_hurt"))),
    ("IPC", ("mischief", "smashed", "damaged", "destroyed", "damage to property"), (("425", "rule:mischief"), ("427", "rule:mischief_damage"))),
    ("IPC", ("entered", "without permission", "trespass"), (("441", "rule:trespass"), ("447", "rule:trespass_punishment"))),
    ("IPC", ("entrusted", "safe custody", "misappropriated", "pocketed", "breach of trust"), (("405", "rule:criminal_breach_of_trust"), ("406", "rule:punishment_cbt"))),
)

_ALL_CUE_PATTERNS: tuple[str, ...] = tuple(
    sorted(
        {
            *(kw for _, kws, _ in _CUE_RULES for kw in kws),
            "beat", "hurt", "threatened", "threat",
            "cheating", "cheat", "falsely represented", "forged", "false",
            "transferred", "misappropriated", "induc",
        }
    )
)
_CUE_MATCHER = _AhoCorasickMatcher(_ALL_CUE_PATTERNS)


class CasePingPipeline:
    """Runs Steps 1-7 across all governing Acts selected for a case."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SQLiteLawStore,
        bm25_indexes: dict[str, BM25Index],
        llm: LLMClient,
        vector_store: VectorSearchBackend | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.bm25_indexes = {k.upper(): v for k, v in bm25_indexes.items()}
        self.llm = llm
        self.vector_store = vector_store
        self.reranker = reranker

    @staticmethod
    def _facts_for_plan(
        facts: list[ExtractedFact],
        plan: SelectedActPlan,
        *,
        total_plans: int,
    ) -> list[ExtractedFact]:
        if total_plans == 1:
            return facts
        matched = [f for f in facts if f.fact_domain == plan.module]
        return matched if matched else facts

    def _inject_mandatory_candidates(
        self,
        *,
        act: str,
        law_type: str,
        case_text: str,
        extraction,
        merged: list[RetrievalCandidate],
        _text_cues: set[str] | None = None,
    ) -> list[RetrievalCandidate]:
        """
        Apply explicit legal domain rules before verification in O(1) using pre-scanned cues.
        """
        cues = _text_cues if _text_cues is not None else _CUE_MATCHER.find_all(case_text.lower())
        relief_cues = (
            _CUE_MATCHER.find_all(" ".join(extraction.relief_sought).lower())
            if act == "CONTRACT_1872"
            else set()
        )
        combined_cues = cues | relief_cues

        to_add: list[tuple[str, str]] = []
        for rule_act, keywords, additions in _CUE_RULES:
            if rule_act != act:
                continue
            pool = combined_cues if (act == "CONTRACT_1872" and additions[0][0] == "73") else cues
            if any(k in pool for k in keywords):
                to_add.extend(additions)

        if act == "BNS":
            if extraction.family_metadata.cruelty_alleged:
                to_add.extend([("85", "rule:matrimonial_cruelty"), ("86", "rule:cruelty_definition")])
            if ({"stole", "theft", "jewellery"} & cues) and ({"beat", "hurt", "threatened", "threat"} & cues):
                to_add.append(("309", "rule:robbery_with_hurt"))
            if ({"cheating", "cheat", "falsely represented"} & cues) or (
                ({"forged", "false"} & cues) and ({"transferred", "misappropriated", "induc"} & cues)
            ):
                to_add.append(("318", "rule:cheating"))
        elif act == "IPC" and extraction.family_metadata.cruelty_alleged:
            to_add.append(("498A", "rule:matrimonial_cruelty"))

        existing_map = {c.section: c for c in merged}
        missing_nums = [sec for sec, _ in to_add if sec not in existing_map]
        db_secs = self.store.get_sections_by_numbers(act, missing_nums) if missing_nums else {}

        for sec, reason_tag in to_add:
            if sec in existing_map:
                if reason_tag not in existing_map[sec].source_paths:
                    existing_map[sec].source_paths.append(reason_tag)
                continue
            if sec not in db_secs:
                continue
            sec_obj = db_secs[sec]
            if not sec_obj.is_active:
                continue
            cand = RetrievalCandidate(
                act=act,
                law_type=law_type,  # type: ignore[arg-type]
                section=sec,
                title=sec_obj.title,
                score=0.95,
                source_paths=[reason_tag],
                matched_fact_ids=[],
            )
            merged.append(cand)
            existing_map[sec] = cand
        return merged

    def run(
        self,
        *,
        case_id: str,
        case_text: str,
        custom_act: str | None = None,
    ) -> tuple[CaseNote, list[RetrievalCandidate]]:
        """Execute the full pipeline and return (CaseNote, merged RetrievalCandidates)."""
        # Step 2: Summarise facts, domains, key dates, relief sought, and family metadata
        extraction = extract_case_facts(case_text, self.llm)

        # Step 3: Deterministically pick criminal/civil/family Acts and apply date rules
        law_selection = select_laws_for_case(
            extraction, custom_act=custom_act, case_text=case_text
        )

        # Pre-scan case text once in O(|text|) for mandatory rules & post-verification hard checks.
        text_cues = _CUE_MATCHER.find_all(case_text.lower())

        all_verified: list[VerifiedSection] = []
        all_candidates: list[RetrievalCandidate] = []
        all_rejected: list[dict[str, str]] = []

        for plan in law_selection.selected_acts:
            act = plan.act
            if act not in self.bm25_indexes:
                all_rejected.append(
                    {
                        "act": act,
                        "section": "*",
                        "reason": f"No BM25 index loaded for statute '{act}'.",
                    }
                )
                continue

            bm25 = self.bm25_indexes[act]
            plan_facts = self._facts_for_plan(
                extraction.facts, plan, total_plans=len(law_selection.selected_acts)
            )

            # Step 4: Search each fact (its categories + General + global fallback)
            per_fact_candidates: list[list[RetrievalCandidate]] = []
            for fact in plan_facts:
                fact_cands = retrieve_for_fact(
                    act=act,
                    law_type=plan.law_type,
                    fact=fact,
                    bm25_index=bm25,
                    vector_store=self.vector_store,
                    top_k=self.settings.top_k_per_search,
                    global_fallback_k=self.settings.global_fallback_k,
                    bm25_weight=self.settings.bm25_weight,
                    embedding_weight=self.settings.embedding_weight,
                    enable_category_routing=self.settings.enable_category_routing,
                )

                if self.settings.use_reranker and self.reranker is not None:
                    fact_cands = self.reranker.rerank(
                        query=fact.description,
                        act=act,
                        candidates=fact_cands,
                        store=self.store,
                        top_k=self.settings.candidates_per_fact_to_llm,
                        cutoff=self.settings.reranker_cutoff,
                    )
                else:
                    fact_cands = fact_cands[: self.settings.candidates_per_fact_to_llm]

                per_fact_candidates.append(fact_cands)

            # Step 5: Merge across facts and expand related links + mandatory domain rules
            merged_candidates = merge_and_expand_related(
                act=act,
                law_type=plan.law_type,
                per_fact_candidates=per_fact_candidates,
                store=self.store,
            )
            merged_candidates = self._inject_mandatory_candidates(
                act=act,
                law_type=plan.law_type,
                case_text=case_text,
                extraction=extraction,
                merged=merged_candidates,
                _text_cues=text_cues,
            )
            # Single-pass O(C) bucketed selection across mandatory rules, fact queues, and related links (max 18)
            selected_map: dict[str, RetrievalCandidate] = {}
            related_cands: list[RetrievalCandidate] = []
            for c in merged_candidates:
                if any(p.startswith("rule:") for p in c.source_paths):
                    selected_map[c.section] = c
                elif any(p.startswith("related_to:") for p in c.source_paths):
                    related_cands.append(c)

            fact_budget = max(0, 18 - min(len(related_cands), 4))
            fact_queues = deque(deque(fc) for fc in per_fact_candidates if fc)
            while fact_queues and len(selected_map) < fact_budget:
                q = fact_queues.popleft()
                cand = q.popleft()
                if cand.section not in selected_map:
                    selected_map[cand.section] = cand
                if q:
                    fact_queues.append(q)

            for cand in related_cands:
                if len(selected_map) >= 18:
                    break
                selected_map.setdefault(cand.section, cand)
            for cand in merged_candidates:
                if len(selected_map) >= 18:
                    break
                selected_map.setdefault(cand.section, cand)
            merged_candidates = list(selected_map.values())
            all_candidates.extend(merged_candidates)

            # Step 6: LLM checks each candidate against facts + exceptions
            llm_evaluations = verify_candidates(
                act=act,
                law_type=plan.law_type,
                module=plan.module,
                case_text=case_text,
                extraction=extraction,
                candidates=merged_candidates,
                store=self.store,
                llm=self.llm,
                enable_ingredient_check=self.settings.enable_ingredient_check,
            )

            # Step 7: Deterministic code guardrails
            verified, rejected = apply_guardrails(
                act=act,
                module=plan.module,
                case_text=case_text,
                retrieved_candidates=merged_candidates,
                llm_evaluations=llm_evaluations,
                store=self.store,
            )
            all_verified.extend(verified)
            all_rejected.extend(rejected)

        # Hard check: reuse single-pass Aho-Corasick cues without re-scanning case_text
        selected_act_names = {p.act for p in law_selection.selected_acts}
        returned_pairs = {
            (v.act, v.section)
            for v in all_verified
            if v.status in {"applies", "needs_more_information"}
        }
        hard_expected: list[tuple[str, str, str]] = []
        if "BNS" in selected_act_names and "cheating" in text_cues:
            hard_expected.append(("BNS", "318", "Case text explicitly names 'cheating'"))
        if "IPC" in selected_act_names and ({"mischief", "smashed"} & text_cues):
            hard_expected.append(("IPC", "425", "Case text describes mischief / smashing property"))
            hard_expected.append(("IPC", "427", "Case text describes mischief causing Rs. 50+ property damage"))
        for h_act, h_sec, h_msg in hard_expected:
            if (h_act, h_sec) not in returned_pairs:
                warn = f"HARD CHECK WARNING: {h_msg}, but {h_act} Section {h_sec} was omitted from verified results."
                law_selection.needs_human_review = True
                law_selection.review_reasons.append(warn)
                all_rejected.append({"act": h_act, "section": h_sec, "reason": warn})

        note = CaseNote(
            case_id=case_id,
            disclaimer=LAWYER_REVIEW_DISCLAIMER,
            civil_disclaimer=(
                CIVIL_LIMITATION_DISCLAIMER if law_selection.civil_disclaimer_required else None
            ),
            law_selection=law_selection,
            extraction=extraction,
            verified_sections=all_verified,
            rejected_or_flagged=all_rejected,
        )
        return note, all_candidates
