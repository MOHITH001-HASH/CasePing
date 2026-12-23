"""End-to-end 8-step CasePing pipeline orchestrator (criminal, civil, family, and mixed cases)."""

from __future__ import annotations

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
    ) -> list[RetrievalCandidate]:
        """
        Apply explicit legal domain rules before verification:
        - Civil contract/compensation claim -> always check CONTRACT_1872 s.73 (and s.17 if fraud/forged)
        - Dowry / matrimonial cruelty -> always check BNS s.85 (or IPC s.498A)
        - Multiple offenders acting together -> always check BNS s.3 (for s.3(5))
        """
        text_l = case_text.lower()
        relief_l = " ".join(extraction.relief_sought).lower()
        to_add: list[tuple[str, str]] = []

        if act == "CONTRACT_1872":
            if any(k in text_l or k in relief_l for k in ("compensation", "damages", "breach", "refund", "non-delivery")):
                to_add.extend([("73", "rule:civil_compensation_claim"), ("75", "rule:rescission_compensation")])
            if any(k in text_l for k in ("fraud", "forged", "false", "deceiv", "misrepresent")):
                to_add.extend([("17", "rule:civil_fraud_claim"), ("19", "rule:voidable_fraud")])

        if act == "BNS":
            if extraction.family_metadata.cruelty_alleged or any(
                k in text_l for k in ("dowry", "cruelty", "matrimonial", "harassed")
            ):
                to_add.extend([("85", "rule:matrimonial_cruelty"), ("86", "rule:cruelty_definition")])
            if any(k in text_l for k in ("two men", "both men", "acted together", "acting together", "shared plan", "common intention")):
                to_add.append(("3", "rule:common_intention"))
            if any(k in text_l for k in ("broke open", "break-in", "broke into", "house-breaking", "without permission")):
                to_add.extend([("329", "rule:trespass"), ("331", "rule:house_breaking")])
            if any(k in text_l for k in ("beat", "beaten", "wooden stick", "swelling", "hurt", "assault", "wound")):
                to_add.append(("115", "rule:hurt"))
            if any(k in text_l for k in ("stole", "stolen", "theft", "jewellery")):
                to_add.extend([("303", "rule:theft"), ("305", "rule:theft_in_dwelling")])
            if any(k in text_l for k in ("stole", "theft", "jewellery")) and any(
                k in text_l for k in ("beat", "hurt", "threatened", "threat")
            ):
                to_add.append(("309", "rule:robbery_with_hurt"))
            if any(k in text_l for k in ("threaten", "threatened", "threat to", "intimidat")):
                to_add.append(("351", "rule:criminal_intimidation"))
            if any(k in text_l for k in ("cheating", "cheat", "falsely represented")) or (
                any(k in text_l for k in ("forged", "false"))
                and any(k in text_l for k in ("transferred", "misappropriated", "induc"))
            ):
                to_add.append(("318", "rule:cheating"))
            if any(k in text_l for k in ("forged", "forgery", "false document")):
                to_add.extend([("336", "rule:forgery"), ("340", "rule:using_forged_document")])
            if any(k in text_l for k in ("entrusted", "safe custody", "misappropriated", "pocketed", "breach of trust")):
                to_add.append(("316", "rule:criminal_breach_of_trust"))

        if act == "CONSUMER_2019":
            if any(k in text_l for k in ("consumer complaint", "consumer protection", "district commission", "redressal commission", "defective", "deficient", "deficiency in service")):
                to_add.extend([
                    ("35", "rule:consumer_complaint"),
                    ("2", "rule:consumer_definitions"),
                    ("34", "rule:consumer_jurisdiction"),
                    ("39", "rule:consumer_reliefs"),
                ])

        if act == "SPECIFIC_RELIEF_1963":
            if "specific performance" in text_l:
                to_add.extend([
                    ("10", "rule:specific_performance"),
                    ("14", "rule:contracts_not_enforceable"),
                    ("16", "rule:personal_bars"),
                    ("20", "rule:substituted_performance"),
                ])
            if "perpetual injunction" in text_l or "injunction" in text_l:
                to_add.append(("38", "rule:perpetual_injunction"))

        if act == "TPA_1882":
            if any(k in text_l for k in ("lease", "tenancy", "month-to-month", "notice to quit")):
                to_add.extend([("105", "rule:lease_defined"), ("106", "rule:lease_notice")])
            if any(k in text_l for k in ("sale deed", "immovable", "purchase")):
                to_add.extend([("54", "rule:sale_of_immovable"), ("55", "rule:buyer_seller_liabilities")])

        if act == "HMA_1955":
            if "cruelty" in text_l or "divorce" in text_l:
                to_add.append(("13", "rule:divorce_cruelty"))
            if "maintenance" in text_l or "pendente lite" in text_l:
                to_add.append(("24", "rule:interim_maintenance"))

        if act == "SMA_1954":
            if "mutual consent" in text_l or "mutually agreed" in text_l:
                to_add.extend([("28", "rule:mutual_consent_divorce"), ("29", "rule:one_year_bar")])

        if act == "IPC":
            if extraction.family_metadata.cruelty_alleged or any(
                k in text_l for k in ("dowry", "cruelty", "matrimonial", "harassed")
            ):
                to_add.append(("498A", "rule:matrimonial_cruelty"))
            if any(k in text_l for k in ("two men", "both men", "acted together", "acting together", "shared plan", "common intention")):
                to_add.append(("34", "rule:common_intention"))
            if any(k in text_l for k in ("fracture", "grievous hurt")):
                to_add.extend([("320", "rule:grievous_hurt"), ("325", "rule:punishment_grievous_hurt")])
            if any(k in text_l for k in ("mischief", "smashed", "damaged", "destroyed", "damage to property")):
                to_add.extend([("425", "rule:mischief"), ("427", "rule:mischief_damage")])
            if any(k in text_l for k in ("entered", "without permission", "trespass")):
                to_add.extend([("441", "rule:trespass"), ("447", "rule:trespass_punishment")])
            if any(k in text_l for k in ("entrusted", "safe custody", "misappropriated", "pocketed", "breach of trust")):
                to_add.extend([("405", "rule:criminal_breach_of_trust"), ("406", "rule:punishment_cbt")])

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
            )
            # Keep verification balanced across ALL facts + mandatory rules + related links (up to 18 total)
            rule_cands = [c for c in merged_candidates if any(p.startswith("rule:") for p in c.source_paths)]
            related_cands = [c for c in merged_candidates if any(p.startswith("related_to:") for p in c.source_paths)]
            selected_map: dict[str, RetrievalCandidate] = {c.section: c for c in rule_cands}

            # Reserve up to 4 slots for top related_to links, then fill remaining via round-robin across facts
            max_len = max((len(fc) for fc in per_fact_candidates), default=0)
            fact_budget = max(0, 18 - min(len(related_cands), 4))
            for idx in range(max_len):
                for fc in per_fact_candidates:
                    if idx < len(fc):
                        cand = fc[idx]
                        if cand.section not in selected_map:
                            selected_map[cand.section] = cand
                        if len(selected_map) >= fact_budget:
                            break
                if len(selected_map) >= fact_budget:
                    break
            for cand in related_cands:
                if len(selected_map) >= 18:
                    break
                if cand.section not in selected_map:
                    selected_map[cand.section] = cand
            for cand in merged_candidates:
                if len(selected_map) >= 18:
                    break
                if cand.section not in selected_map:
                    selected_map[cand.section] = cand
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

        # Hard check: flag if the case text explicitly names an offence (e.g. 'cheating' / 'mischief')
        # that failed to appear in the verified output
        text_l = case_text.lower()
        selected_act_names = {p.act for p in law_selection.selected_acts}
        returned_pairs = {
            (v.act, v.section)
            for v in all_verified
            if v.status in {"applies", "needs_more_information"}
        }
        hard_expected: list[tuple[str, str, str]] = []
        if "BNS" in selected_act_names and "cheating" in text_l:
            hard_expected.append(("BNS", "318", "Case text explicitly names 'cheating'"))
        if "IPC" in selected_act_names and any(k in text_l for k in ("mischief", "smashed")):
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
