"""BM25 keyword index over LawChunk records with category filtering and disk persistence."""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path

from src.models import LawChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for legal keyword matching."""
    return _TOKEN_RE.findall(text.lower())


class _FallbackBM25:
    """Minimal pure-Python BM25Okapi fallback if `rank_bm25` is not installed yet."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus]
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf = {
            term: math.log((self.corpus_size - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def get_scores(self, query: list[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        for term in query:
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for idx, freq in enumerate(self.doc_freqs):
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class BM25Index:
    """Keyword search index built from statute chunks."""

    def __init__(self, chunks: list[LawChunk]) -> None:
        self.chunks = chunks
        self._tokenized = [tokenize(c.text) for c in chunks]
        self._token_sets = [set(toks) for toks in self._tokenized]
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None
        except ImportError:
            self._bm25 = _FallbackBM25(self._tokenized) if self._tokenized else None

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        categories: set[str] | None = None,
    ) -> list[tuple[LawChunk, float]]:
        """Search chunks by BM25 score, optionally restricted to chunks sharing any category tag."""
        if not self.chunks or self._bm25 is None:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        query_set = set(tokens)
        scores = self._bm25.get_scores(tokens)
        ranked: list[tuple[LawChunk, float]] = []
        for chunk, tok_set, score in zip(self.chunks, self._token_sets, scores):
            if categories is not None and not (set(chunk.categories) & categories):
                continue
            f_score = float(score)
            if f_score > 0.0:
                ranked.append((chunk, f_score))
            elif len(self.chunks) <= 3:
                # rank_bm25 yields negative IDF on 1-2 document corpora; fall back to overlap count
                overlap = len(query_set & tok_set)
                if overlap > 0:
                    ranked.append((chunk, float(overlap)))

        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self.chunks, fh)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        class _CompatUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module.startswith("caseping."):
                    module = "src." + module[len("caseping.") :]
                return super().find_class(module, name)

        with path.open("rb") as fh:
            chunks = _CompatUnpickler(fh).load()
        return cls(chunks)
