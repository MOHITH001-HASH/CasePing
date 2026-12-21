"""Cross-encoder reranker wrapper (bge-reranker-v2-m3 / Qwen3-Reranker-0.6B)."""

from __future__ import annotations

from src.models import RetrievalCandidate
from src.storage.sqlite_store import SQLiteLawStore


class CrossEncoderReranker:
    """Lazy-loaded SentenceTransformer CrossEncoder reranker with optional cutoff."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for reranking. "
                    "Install with `pip install sentence-transformers`."
                ) from exc
            self._model = CrossEncoder(self.model_name, trust_remote_code=True)

    def rerank(
        self,
        *,
        query: str,
        act: str,
        candidates: list[RetrievalCandidate],
        store: SQLiteLawStore,
        top_k: int | None = None,
        cutoff: float | None = None,
    ) -> list[RetrievalCandidate]:
        """Score (query, section_text) pairs and filter by cutoff / top_k."""
        if not candidates:
            return []

        self._ensure_model()
        sec_map = store.get_sections_by_numbers(act, [c.section for c in candidates])

        pairs: list[tuple[str, str]] = []
        valid_candidates: list[RetrievalCandidate] = []
        for cand in candidates:
            sec = sec_map.get(cand.section)
            if not sec:
                continue
            passage = f"Section {sec.section} {sec.title}: {sec.text}"
            pairs.append((query, passage))
            valid_candidates.append(cand)

        if not pairs:
            return []

        scores = self._model.predict(pairs)
        reranked: list[RetrievalCandidate] = []
        for cand, score in zip(valid_candidates, scores):
            f_score = float(score)
            if cutoff is not None and f_score < cutoff:
                continue
            cand.score = f_score
            reranked.append(cand)

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_k] if top_k is not None else reranked
