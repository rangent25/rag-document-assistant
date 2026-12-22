"""Lexical retrieval: BM25 (default) and TF-IDF cosine similarity.

Both rankers are implemented from scratch with the standard library, so the
project runs anywhere Python 3.10+ runs — no API keys, no downloads.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .documents import Chunk

STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have how in is it its of on or
    that the their this to was what when where which who why will with
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class Retriever:
    """In-memory index over chunks, ranked by BM25 or TF-IDF cosine."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._tokens: list[list[str]] = [tokenize(c.text) for c in self.chunks]
        self._term_freqs: list[Counter] = [Counter(t) for t in self._tokens]
        self._doc_freq: Counter = Counter()
        for freqs in self._term_freqs:
            self._doc_freq.update(freqs.keys())
        self._avg_len = (
            sum(len(t) for t in self._tokens) / len(self._tokens)
            if self._tokens
            else 0.0
        )

    def __len__(self) -> int:
        return len(self.chunks)

    # -- scoring ---------------------------------------------------------

    def _idf(self, term: str) -> float:
        """BM25-style inverse document frequency (always positive)."""
        n = len(self.chunks)
        df = self._doc_freq.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25_scores(self, query_terms: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores = [0.0] * len(self.chunks)
        for term in query_terms:
            idf = self._idf(term)
            for i, freqs in enumerate(self._term_freqs):
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                doc_len = len(self._tokens[i]) or 1
                norm = 1 - b + b * doc_len / (self._avg_len or 1)
                scores[i] += idf * (tf * (k1 + 1)) / (tf + k1 * norm)
        return scores

    def _tfidf_scores(self, query_terms: list[str]) -> list[float]:
        def vector(freqs: Counter) -> dict[str, float]:
            return {
                term: (1 + math.log(count)) * self._idf(term)
                for term, count in freqs.items()
            }

        query_vec = vector(Counter(query_terms))
        query_norm = math.sqrt(sum(v * v for v in query_vec.values())) or 1.0
        scores: list[float] = []
        for freqs in self._term_freqs:
            doc_vec = vector(freqs)
            dot = sum(query_vec[t] * doc_vec.get(t, 0.0) for t in query_vec)
            doc_norm = math.sqrt(sum(v * v for v in doc_vec.values())) or 1.0
            scores.append(dot / (query_norm * doc_norm))
        return scores

    def search(
        self, query: str, top_k: int = 3, method: str = "bm25"
    ) -> list[SearchResult]:
        """Return the *top_k* chunks matching *query*, best first."""
        if method not in ("bm25", "tfidf"):
            raise ValueError(f"unknown method {method!r}; use 'bm25' or 'tfidf'")
        query_terms = tokenize(query)
        if not query_terms or not self.chunks:
            return []
        scores = (
            self._bm25_scores(query_terms)
            if method == "bm25"
            else self._tfidf_scores(query_terms)
        )
        ranked = sorted(
            (SearchResult(self.chunks[i], s) for i, s in enumerate(scores) if s > 0),
            key=lambda r: (-r.score, r.chunk.chunk_id),
        )
        return ranked[: max(top_k, 0)]

    # -- persistence -----------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Persist the chunk index as JSON (statistics are rebuilt on load)."""
        target = Path(path)
        payload = {
            "version": 1,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Retriever":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk.from_dict(c) for c in payload["chunks"]])
