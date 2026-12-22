"""Extractive, cited answer composition.

No language model is called. The answer is assembled from the most relevant
sentences of the retrieved chunks, each followed by its citation, so every
statement can be traced back to a source file and chunk. This keeps the
project fully offline and free to run; swapping in an LLM generator later
only means replacing :func:`compose_answer`.
"""

from __future__ import annotations

import re

from .retrieval import SearchResult, tokenize

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


def _sentences(text: str) -> list[str]:
    # Only punctuated sentences: headings/titles make poor answer sentences.
    return [s.strip() for s in _SENTENCE_RE.findall(text)]


def compose_answer(
    query: str, results: list[SearchResult], max_sentences: int = 4
) -> str:
    """Build a cited answer from retrieved chunks (best sentences first)."""
    if not results:
        return (
            "No relevant passages were found in the indexed documents for "
            f"that question. Try different keywords, or index more documents."
        )

    query_terms = set(tokenize(query))
    candidates: list[tuple[float, int, str, str]] = []  # score, rank, sentence, citation
    for rank, result in enumerate(results):
        for sentence in _sentences(result.chunk.text):
            if len(sentence.split()) < 4:
                continue  # fragments make poor answer sentences
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap == 0:
                continue
            # Prefer query-term coverage; break ties toward higher-ranked chunks.
            score = overlap - rank * 0.01
            candidates.append((score, rank, sentence, result.chunk.citation))

    if candidates:
        best_overlap = max(round(c[0]) for c in candidates)
        if best_overlap >= 4:
            # A sentence matching one common term is noise next to strong hits.
            candidates = [c for c in candidates if round(c[0]) >= 2]

    if not candidates:
        # Chunks matched but no single sentence contains a query term
        # (e.g. terms spread across sentences): quote the top chunk.
        top = results[0].chunk
        snippet = top.text if len(top.text) <= 400 else top.text[:397] + "..."
        return f"{snippet} {top.citation}"

    candidates.sort(key=lambda c: -c[0])
    chosen: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for _score, rank, sentence, citation in candidates:
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        chosen.append((rank, sentence, citation))
        if len(chosen) >= max_sentences:
            break

    # Present sentences in retrieval-rank order for a readable answer.
    chosen.sort(key=lambda c: c[0])
    return " ".join(f"{sentence} {citation}" for _rank, sentence, citation in chosen)
