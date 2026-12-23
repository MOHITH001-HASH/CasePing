"""Compressed inverted-index BM25 search with bitmask category filtering and safe JSON persistence."""

from __future__ import annotations

import heapq
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.models import LawChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for legal keyword matching."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """
    Space- and time-efficient BM25Okapi inverted index over LawChunk records.

    Time complexity:
      - Build: O(N * L) single pass; frees raw token lists immediately after indexing.
      - Search: O(sum_{t in Q} df(t) + H log K) using sparse posting lists, bitmask category checks,
        and heapq.nlargest top-K selection.
    Space complexity:
      - Single copy of LawChunk payloads + compact postings dict (no duplicate per-doc token lists/sets).
    """

    def __init__(self, chunks: list[LawChunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._num_docs = len(chunks)

        # Bitmask dictionary for O(1) bitwise category filtering
        self._cat_bits: dict[str, int] = {}
        self._doc_cat_masks: list[int] = [0] * self._num_docs
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_denom: list[float] = [0.0] * self._num_docs
        self._idf: dict[str, float] = {}

        if not chunks:
            return

        doc_lens: list[int] = [0] * self._num_docs
        total_len = 0
        for doc_id, chunk in enumerate(chunks):
            mask = 0
            for cat in chunk.categories:
                bit = self._cat_bits.get(cat)
                if bit is None:
                    bit = 1 << len(self._cat_bits)
                    self._cat_bits[cat] = bit
                mask |= bit
            self._doc_cat_masks[doc_id] = mask

            tokens = tokenize(chunk.text)
            dl = len(tokens)
            doc_lens[doc_id] = dl
            total_len += dl

            if tokens:
                tf_map = Counter(tokens)
                for term, tf in tf_map.items():
                    self._postings[term].append((doc_id, tf))

        avgdl = (total_len / self._num_docs) if self._num_docs else 1.0
        avgdl = avgdl or 1.0
        for doc_id, dl in enumerate(doc_lens):
            self._doc_denom[doc_id] = k1 * (1.0 - b + b * (dl / avgdl))

        n_docs = self._num_docs
        for term, plist in self._postings.items():
            df = len(plist)
            # Non-negative Robertson/Lucene-style IDF handles small 1-3 doc corpora cleanly as well.
            self._idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _category_mask(self, categories: set[str] | None) -> int | None:
        if categories is None:
            return None
        mask = 0
        for cat in categories:
            mask |= self._cat_bits.get(cat, 0)
        return mask

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        categories: set[str] | None = None,
    ) -> list[tuple[LawChunk, float]]:
        """Search chunks by BM25 score via posting lists, optionally filtered by category bitmask."""
        if not self.chunks or top_k <= 0:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        target_mask = self._category_mask(categories)
        if target_mask == 0:
            return []

        query_counts = Counter(tokens)
        acc: dict[int, float] = {}
        k1_plus_1 = self.k1 + 1.0
        doc_denom = self._doc_denom
        doc_masks = self._doc_cat_masks

        for term, q_tf in query_counts.items():
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term] * q_tf
            for doc_id, tf in plist:
                if target_mask is not None and not (doc_masks[doc_id] & target_mask):
                    continue
                score = idf * (tf * k1_plus_1) / (tf + doc_denom[doc_id])
                acc[doc_id] = acc.get(doc_id, 0.0) + score

        if not acc:
            return []

        top_pairs = heapq.nlargest(top_k, acc.items(), key=lambda item: item[1])
        chunks = self.chunks
        return [(chunks[doc_id], score) for doc_id, score in top_pairs]

    def save(self, path: Path) -> None:
        """Persist chunks safely as JSON (or legacy pickle if `.pkl` path is requested)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".pkl":
            with path.open("wb") as fh:
                pickle.dump(self.chunks, fh)
            return

        payload = [
            {
                "chunk_id": c.chunk_id,
                "act": c.act,
                "law_type": c.law_type,
                "parent_section": c.parent_section,
                "subsection_label": c.subsection_label,
                "title": c.title,
                "text": c.text,
                "categories": c.categories,
                "related": c.related,
            }
            for c in self.chunks
        ]
        path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        """Load BM25 index from safe JSON format (with legacy `.pkl` compatibility)."""
        if path.suffix.lower() != ".pkl":
            raw_list = json.loads(path.read_text(encoding="utf-8"))
            chunks = [
                LawChunk(
                    chunk_id=str(item["chunk_id"]),
                    act=str(item["act"]),
                    law_type=item.get("law_type", "criminal"),
                    parent_section=str(item["parent_section"]),
                    subsection_label=str(item.get("subsection_label", "full")),
                    title=str(item.get("title", "")),
                    text=str(item.get("text", "")),
                    categories=list(item.get("categories", [])),
                    related=list(item.get("related", [])),
                )
                for item in raw_list
            ]
            return cls(chunks)

        class _CompatUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module.startswith("caseping."):
                    module = "src." + module[len("caseping.") :]
                return super().find_class(module, name)

        with path.open("rb") as fh:
            chunks = _CompatUnpickler(fh).load()
        return cls(chunks)

    @classmethod
    def discover_indexes(cls, processed_dir: Path) -> dict[str, BM25Index]:
        """Load all act indexes from `processed_dir`, preferring safe `.json` over legacy `.pkl`."""
        chosen: dict[str, Path] = {}
        for p in sorted(processed_dir.glob("bm25_*.pkl")):
            act = p.stem.replace("bm25_", "").upper()
            chosen[act] = p
        for p in sorted(processed_dir.glob("bm25_*.json")):
            act = p.stem.replace("bm25_", "").upper()
            chosen[act] = p
        return {act: cls.load(path) for act, path in sorted(chosen.items())}
