"""Multi-path hybrid retrieval (BM25 + dense embeddings) per extracted fact."""

from __future__ import annotations

from collections import defaultdict

from src.categories import GENERAL_CATEGORY, predict_fact_categories
from src.models import ExtractedFact, LawChunk, LawType, RetrievalCandidate
from src.storage.bm25_index import BM25Index
from src.storage.vector_store import VectorSearchBackend


def _normalize_scores(items: list[tuple[LawChunk, float]]) -> dict[str, tuple[LawChunk, float]]:
    if not items:
        return {}
    max_score = max(score for _, score in items) or 1.0
    return {chunk.chunk_id: (chunk, score / max_score) for chunk, score in items}


def retrieve_for_fact(
    *,
    act: str,
    law_type: LawType,
    fact: ExtractedFact,
    bm25_index: BM25Index,
    vector_store: VectorSearchBackend | None,
    top_k: int = 20,
    global_fallback_k: int = 8,
    bm25_weight: float = 0.5,
    embedding_weight: float = 0.5,
    enable_category_routing: bool = True,
) -> list[RetrievalCandidate]:
    """
    Search a single fact across:
    1) Predicted fact categories + General category (when category routing is enabled)
    2) Global search across all sections (always merged in so mis-categorised sections are not lost)
    """
    query_text = " ".join(part for part in [fact.description, *fact.keywords] if part).strip()
    predicted = fact.predicted_categories or predict_fact_categories(
        query_text, fact_domain=fact.fact_domain
    )
    _GENERAL_PRINCIPLE_CUES = (
        "abet",
        "conspir",
        "attempt",
        "good faith",
        "private defence",
        "self-defence",
    )
    query_lower = query_text.lower()
    search_plans: list[tuple[str, set[str] | None, int]] = []
    if enable_category_routing and predicted:
        include_general = law_type == "criminal" and any(cue in query_lower for cue in _GENERAL_PRINCIPLE_CUES)
        routed_cats = set(predicted) | ({GENERAL_CATEGORY} if include_general else set())
        search_plans.append(("category+general", routed_cats, top_k))
        search_plans.append(("global_fallback", None, global_fallback_k))
    else:
        search_plans.append(("global_all", None, top_k))

    section_scores: dict[str, float] = defaultdict(float)
    section_titles: dict[str, str] = {}
    section_paths: dict[str, set[str]] = defaultdict(set)

    for path_name, cats, k in search_plans:
        # Fetch extra chunks so long multi-chunk sections do not crowd out other parent sections
        chunk_fetch_k = k * 2
        bm25_hits = bm25_index.search(query_text, top_k=chunk_fetch_k, categories=cats)
        bm25_norm = _normalize_scores(bm25_hits)

        vec_norm: dict[str, tuple[LawChunk, float]] = {}
        if vector_store is not None:
            vec_hits = vector_store.search(act, query_text, top_k=chunk_fetch_k, categories=cats)
            vec_norm = _normalize_scores(vec_hits)

        all_chunk_ids = set(bm25_norm) | set(vec_norm)
        for cid in all_chunk_ids:
            chunk = bm25_norm[cid][0] if cid in bm25_norm else vec_norm[cid][0]
            b_score = bm25_norm[cid][1] if cid in bm25_norm else 0.0
            v_score = vec_norm[cid][1] if cid in vec_norm else 0.0

            fused = b_score if vector_store is None else (bm25_weight * b_score + embedding_weight * v_score)
            sec = chunk.parent_section
            if fused > section_scores[sec]:
                section_scores[sec] = fused
            section_titles[sec] = chunk.title
            section_paths[sec].add(path_name)

    candidates = [
        RetrievalCandidate(
            act=act.upper(),
            law_type=law_type,
            section=sec,
            title=section_titles[sec],
            score=score,
            source_paths=sorted(section_paths[sec]),
            matched_fact_ids=[fact.fact_id],
        )
        for sec, score in section_scores.items()
    ]
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates
