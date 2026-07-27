"""Reciprocal Rank Fusion.

RRF combines ranked lists from retrievers whose scores are not comparable —
BM25 returns unbounded positive scores, cosine similarity returns [-1, 1].
Normalising and adding them requires tuning that never generalises; RRF sidesteps
this by using only *rank*::

    RRF(d) = sum over retrievers r of  weight_r / (k + rank_r(d))

``k`` (default 60, from Cormack et al. 2009) damps the influence of the very top
ranks so a single retriever cannot dominate the fused list.

A document retrieved at rank 1 by both retrievers scores 2/61; one retrieved at
rank 1 by only one scores 1/61 — so agreement between retrievers is rewarded,
which is exactly the behaviour hybrid search wants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from backend.utils.types import Chunk, ScoredChunk


@dataclass
class RankedList:
    """One retriever's output, in rank order."""

    name: str
    results: Sequence[tuple[Chunk, float]]
    weight: float = 1.0
    extra: dict[str, str] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[RankedList],
    k: int = 60,
    top_n: int | None = None,
) -> list[ScoredChunk]:
    """Fuse ranked lists into a single ordered list of :class:`ScoredChunk`."""
    fused: dict[str, ScoredChunk] = {}

    for ranked in ranked_lists:
        for rank, (chunk, raw_score) in enumerate(ranked.results, start=1):
            entry = fused.get(chunk.chunk_id)
            if entry is None:
                entry = ScoredChunk(chunk=chunk, fused_score=0.0, retriever=ranked.name)
                fused[chunk.chunk_id] = entry
            elif ranked.name not in entry.retriever:
                # Retrieved by more than one strategy — record that.
                entry.retriever = f"{entry.retriever}+{ranked.name}"

            entry.fused_score = (entry.fused_score or 0.0) + ranked.weight / (k + rank)

            # Preserve each retriever's own score and rank for explainability.
            if ranked.name.startswith("dense"):
                entry.dense_score, entry.dense_rank = raw_score, rank
            elif ranked.name.startswith("sparse") or ranked.name.startswith("bm25"):
                entry.sparse_score, entry.sparse_rank = raw_score, rank

    results = sorted(fused.values(), key=lambda s: s.fused_score or 0.0, reverse=True)
    for entry in results:
        entry.score = entry.fused_score or 0.0
    return results[:top_n] if top_n else results


def deduplicate(chunks: Sequence[ScoredChunk], similarity_threshold: float = 0.92
                ) -> list[ScoredChunk]:
    """Drop near-duplicate chunks by normalised text overlap.

    Overlapping chunk windows and repeated boilerplate (headers, footers) often
    surface the same content several times, wasting the LLM's context budget.
    Uses token Jaccard similarity — cheap and adequate for near-exact duplicates.
    """
    kept: list[ScoredChunk] = []
    seen_tokens: list[set[str]] = []

    for candidate in chunks:
        tokens = set(candidate.chunk.text.lower().split())
        if not tokens:
            continue
        duplicate = False
        for existing in seen_tokens:
            union = tokens | existing
            if union and len(tokens & existing) / len(union) >= similarity_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
            seen_tokens.append(tokens)
    return kept
