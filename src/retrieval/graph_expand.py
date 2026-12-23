"""Merge candidates across facts and expand along related-section links with O(1) deduplication."""

from __future__ import annotations

from src.categories import RELATED_SEEDS_BY_ACT
from src.models import LawType, RetrievalCandidate
from src.storage.sqlite_store import SQLiteLawStore


def merge_and_expand_related(
    *,
    act: str,
    law_type: LawType,
    per_fact_candidates: list[list[RetrievalCandidate]],
    store: SQLiteLawStore,
    max_related_per_candidate: int = 4,
    related_decay: float = 0.85,
) -> list[RetrievalCandidate]:
    """
    Merge candidates across all extracted facts for an Act and follow `related` links
    using O(1) set deduplication and batch/cached section lookups.
    """
    merged: dict[str, RetrievalCandidate] = {}
    seen_paths: dict[str, set[str]] = {}
    seen_fids: dict[str, set[str]] = {}

    for fact_cands in per_fact_candidates:
        for cand in fact_cands:
            sec = cand.section
            existing = merged.get(sec)
            if existing is None:
                paths = list(dict.fromkeys(cand.source_paths))
                fids = list(dict.fromkeys(cand.matched_fact_ids))
                merged[sec] = RetrievalCandidate(
                    act=cand.act,
                    law_type=cand.law_type,
                    section=sec,
                    title=cand.title,
                    score=cand.score,
                    source_paths=paths,
                    matched_fact_ids=fids,
                )
                seen_paths[sec] = set(paths)
                seen_fids[sec] = set(fids)
            else:
                if cand.score > existing.score:
                    existing.score = cand.score
                sp = seen_paths[sec]
                for p in cand.source_paths:
                    if p not in sp:
                        sp.add(p)
                        existing.source_paths.append(p)
                sf = seen_fids[sec]
                for fid in cand.matched_fact_ids:
                    if fid not in sf:
                        sf.add(fid)
                        existing.matched_fact_ids.append(fid)

    seed_sections = sorted(merged.values(), key=lambda c: c.score, reverse=True)
    db_sections = store.get_sections_by_numbers(act, [c.section for c in seed_sections])

    related_to_fetch: list[str] = []
    related_parent: dict[str, tuple[str, float]] = {}
    act_seeds = RELATED_SEEDS_BY_ACT.get(act.upper(), {})
    for cand in seed_sections:
        sec_obj = db_sections.get(cand.section)
        links = dict.fromkeys(sec_obj.related) if sec_obj else {}
        for seed_rel in act_seeds.get(cand.section, []):
            links.setdefault(seed_rel, None)
        for idx, rel_num in enumerate(links):
            if idx >= max_related_per_candidate:
                break
            if rel_num not in merged and rel_num not in related_parent:
                related_to_fetch.append(rel_num)
                related_parent[rel_num] = (cand.section, cand.score * related_decay)

    if related_to_fetch:
        rel_objs = store.get_sections_by_numbers(act, related_to_fetch)
        for rel_num, rel_obj in rel_objs.items():
            if not rel_obj.is_active:
                continue
            parent_sec, rel_score = related_parent[rel_num]
            merged[rel_num] = RetrievalCandidate(
                act=act.upper(),
                law_type=law_type,
                section=rel_num,
                title=rel_obj.title,
                score=rel_score,
                source_paths=[f"related_to:{parent_sec}"],
                matched_fact_ids=list(merged[parent_sec].matched_fact_ids),
            )

    result = list(merged.values())
    result.sort(key=lambda c: c.score, reverse=True)
    return result
