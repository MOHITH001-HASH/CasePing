"""Chroma + SentenceTransformer vector store for statutory chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.models import LawChunk, LawType


class VectorSearchBackend(Protocol):
    """Protocol so tests can substitute a fast deterministic vector store."""

    def index_chunks(self, act: str, chunks: list[LawChunk]) -> None: ...

    def search(
        self,
        act: str,
        query: str,
        *,
        top_k: int = 20,
        categories: set[str] | None = None,
    ) -> list[tuple[LawChunk, float]]: ...


class ChromaVectorStore:
    """Chroma-backed dense retrieval using SentenceTransformer embeddings (e.g. Qwen3-Embedding-0.6B)."""

    def __init__(self, persist_dir: Path, embedding_model: str = "Qwen/Qwen3-Embedding-0.6B") -> None:
        self.persist_dir = persist_dir
        self.embedding_model_name = embedding_model
        self._client = None
        self._embedder = None

    def _ensure_clients(self) -> None:
        if self._client is None:
            try:
                import chromadb
            except ImportError as exc:
                raise ImportError(
                    "chromadb is required for vector indexing. Install with `pip install chromadb`."
                ) from exc
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))

        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for dense embeddings. "
                    "Install with `pip install sentence-transformers`."
                ) from exc
            self._embedder = SentenceTransformer(self.embedding_model_name, trust_remote_code=True)

    @staticmethod
    def _collection_name(act: str) -> str:
        safe = "".join(ch if ch.isalnum() else "_" for ch in act.lower())
        return f"caseping_{safe}"

    def index_chunks(self, act: str, chunks: list[LawChunk]) -> None:
        self._ensure_clients()
        col_name = self._collection_name(act)
        try:
            self._client.delete_collection(col_name)
        except Exception:
            pass
        collection = self._client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )
        if not chunks:
            return

        texts = [c.text for c in chunks]
        embeddings = self._embedder.encode(texts, normalize_embeddings=True).tolist()
        metadatas = [
            {
                "act": c.act,
                "law_type": c.law_type,
                "parent_section": c.parent_section,
                "subsection_label": c.subsection_label,
                "title": c.title,
                "categories": "|" + "|".join(c.categories) + "|",
                "related": ",".join(c.related),
            }
            for c in chunks
        ]
        collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        act: str,
        query: str,
        *,
        top_k: int = 20,
        categories: set[str] | None = None,
    ) -> list[tuple[LawChunk, float]]:
        self._ensure_clients()
        collection = self._client.get_collection(self._collection_name(act))
        query_emb = self._embedder.encode([query], normalize_embeddings=True).tolist()[0]

        fetch_k = top_k * 3 if categories else top_k
        res = collection.query(query_embeddings=[query_emb], n_results=fetch_k)

        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        results: list[tuple[LawChunk, float]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            cats = [c for c in str(meta.get("categories", "")).split("|") if c]
            if categories is not None and not (set(cats) & categories):
                continue
            rel = [r for r in str(meta.get("related", "")).split(",") if r]
            raw_lt = str(meta.get("law_type", "criminal")).lower()
            law_type: LawType = "civil" if raw_lt == "civil" else "criminal"
            chunk = LawChunk(
                chunk_id=cid,
                act=str(meta.get("act", act.upper())),
                law_type=law_type,
                parent_section=str(meta.get("parent_section", "")),
                subsection_label=str(meta.get("subsection_label", "full")),
                title=str(meta.get("title", "")),
                text=doc,
                categories=cats,
                related=rel,
            )
            similarity = max(0.0, 1.0 - float(dist))
            results.append((chunk, similarity))
            if len(results) >= top_k:
                break
        return results
