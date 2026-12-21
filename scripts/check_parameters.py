"""Offline retrieval parameter sweep across tuning & unseen cases (Stage 4 preparation)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import STATUTE_REGISTRY, Settings
from src.models import ExtractedFact, RetrievalCandidate
from src.retrieval.graph_expand import merge_and_expand_related
from src.retrieval.hybrid import retrieve_for_fact
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore


@dataclass
class SweepConfig:
    name: str
    top_k_per_search: int
    global_fallback_k: int
    candidates_per_fact: int
    enable_category_routing: bool
    use_keywords: bool
    expand_related: bool


def evaluate_config(
    cfg: SweepConfig,
    *,
    cases: list[dict],
    store: SQLiteLawStore,
    bm25_indexes: dict[str, BM25Index],
) -> tuple[dict[str, float], list[dict]]:
    by_domain: dict[str, list[float]] = defaultdict(list)
    mrr_list: list[float] = []
    details: list[dict] = []

    for case in cases:
        expected_by_act: dict[str, set[str]] = {}
        if "expected_sections_by_act" in case:
            expected_by_act = {
                act: {str(s) for s in secs}
                for act, secs in case["expected_sections_by_act"].items()
            }
        else:
            act = str(case["expected_act"]).upper()
            expected_by_act[act] = {str(s) for s in case.get("expected_sections", [])}

        raw_facts = case.get("offline_facts", [])
        facts = [
            ExtractedFact(
                fact_id=f["fact_id"],
                description=f["description"],
                quote=f["quote"],
                fact_domain=f.get("fact_domain", "criminal"),
                keywords=f.get("keywords", []) if cfg.use_keywords else [],
            )
            for f in raw_facts
        ]

        total_expected = sum(len(v) for v in expected_by_act.values())
        total_hits = 0
        missed: list[str] = []
        best_rr = 0.0

        for act, exp_secs in expected_by_act.items():
            bm25 = bm25_indexes[act]
            law_type = STATUTE_REGISTRY.get(act, {}).get("law_type", "criminal")
            act_facts = [
                f
                for f in facts
                if (len(expected_by_act) == 1)
                or (f.fact_domain == ("family" if act in {"HMA_1955", "SMA_1954"} else law_type))
            ] or facts

            per_fact: list[list[RetrievalCandidate]] = []
            for fact in act_facts:
                cands = retrieve_for_fact(
                    act=act,
                    law_type=law_type,  # type: ignore[arg-type]
                    fact=fact,
                    bm25_index=bm25,
                    vector_store=None,
                    top_k=cfg.top_k_per_search,
                    global_fallback_k=cfg.global_fallback_k,
                    enable_category_routing=cfg.enable_category_routing,
                )
                per_fact.append(cands[: cfg.candidates_per_fact])

            if cfg.expand_related:
                merged = merge_and_expand_related(
                    act=act,
                    law_type=law_type,  # type: ignore[arg-type]
                    per_fact_candidates=per_fact,
                    store=store,
                )
            else:
                # Merge without related-section graph expansion
                seen: dict[str, RetrievalCandidate] = {}
                for fc in per_fact:
                    for c in fc:
                        if c.section not in seen or c.score > seen[c.section].score:
                            seen[c.section] = c
                merged = sorted(seen.values(), key=lambda c: c.score, reverse=True)

            retrieved_order = [c.section for c in merged]
            retrieved_set = set(retrieved_order)
            hits = exp_secs & retrieved_set
            total_hits += len(hits)
            for m in sorted(exp_secs - retrieved_set):
                missed.append(f"{act}:{m}")

            for rank_idx, sec in enumerate(retrieved_order, start=1):
                if sec in exp_secs:
                    best_rr = max(best_rr, 1.0 / rank_idx)
                    break

        recall = (total_hits / total_expected) if total_expected else 1.0
        domain = str(case.get("domain", "criminal"))
        by_domain[domain].append(recall)
        by_domain["overall"].append(recall)
        mrr_list.append(best_rr)
        details.append({"case_id": case["case_id"], "domain": domain, "recall": recall, "missed": missed})

    summary = {k: sum(v) / len(v) for k, v in by_domain.items() if v}
    summary["mrr"] = sum(mrr_list) / len(mrr_list) if mrr_list else 0.0
    return summary, details


def main() -> None:
    settings = Settings()
    store = SQLiteLawStore(settings.sqlite_path)
    bm25_indexes = {
        p.stem.replace("bm25_", "").upper(): BM25Index.load(p)
        for p in settings.processed_dir.glob("bm25_*.pkl")
    }

    all_cases = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((settings.data_dir / "cases").glob("*.json"))
    ]
    tune_cases = [c for c in all_cases if c.get("split", "tune") == "tune"]
    unseen_cases = [c for c in all_cases if c.get("split") == "unseen"]

    configs = [
        SweepConfig("baseline_k20_cap8_cat_kw_rel", 20, 8, 8, True, True, True),
        SweepConfig("no_category_routing", 20, 8, 8, False, True, True),
        SweepConfig("no_keywords", 20, 8, 8, True, False, True),
        SweepConfig("no_related_expansion", 20, 8, 8, True, True, False),
        SweepConfig("tight_cap5_k10", 10, 5, 5, True, True, True),
        SweepConfig("wide_cap12_k30", 30, 12, 12, True, True, True),
    ]

    print(f"=== TUNING SET ({len(tune_cases)} cases) ===")
    print(f"{'Config':<30} {'Overall':>8} {'Crim':>7} {'Civil':>7} {'Mixed':>7} {'MRR':>7}  Missed")
    for cfg in configs:
        summary, details = evaluate_config(cfg, cases=tune_cases, store=store, bm25_indexes=bm25_indexes)
        missed_all = [m for d in details for m in d["missed"]]
        print(
            f"{cfg.name:<30} "
            f"{summary.get('overall', 0):>8.3f} "
            f"{summary.get('criminal', 0):>7.3f} "
            f"{summary.get('civil', 0):>7.3f} "
            f"{summary.get('mixed', 0):>7.3f} "
            f"{summary.get('mrr', 0):>7.3f}  "
            f"{missed_all}"
        )

    print(f"\n=== UNSEEN SET ({len(unseen_cases)} cases) with baseline_k20_cap8_cat_kw_rel ===")
    unseen_summary, unseen_details = evaluate_config(
        configs[0], cases=unseen_cases, store=store, bm25_indexes=bm25_indexes
    )
    for d in unseen_details:
        print(f"  [{d['domain']}] {d['case_id']}: recall={d['recall']:.3f}, missed={d['missed']}")
    print("  Unseen summary:", {k: round(v, 3) for k, v in unseen_summary.items()})


if __name__ == "__main__":
    main()
