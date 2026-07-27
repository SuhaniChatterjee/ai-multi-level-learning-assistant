"""Contextual compression.

A retrieved chunk is relevant *as a whole*, but often only two of its eight
sentences bear on the question. Passing all eight wastes the context window and
measurably hurts accuracy — models attend worse to information buried in long,
partly-irrelevant context ("lost in the middle").

This module scores each sentence against the query and keeps the ones that
matter, always preserving original sentence order so the text stays readable.
It uses the embedder that is already loaded, so compression costs one extra
batch encode and no new dependency.
"""

from __future__ import annotations

from typing import Sequence

from backend.config.settings import CompressionConfig
from backend.embeddings.embedder import Embedder
from backend.utils.observability import get_logger
from backend.utils.text import split_sentences, tokenize
from backend.utils.types import ScoredChunk

logger = get_logger(__name__)


class ContextCompressor:
    """Sentence-level extractive compression of retrieved chunks."""

    def __init__(self, config: CompressionConfig | None = None,
                 embedder: Embedder | None = None) -> None:
        self.config = config or CompressionConfig()
        self.embedder = embedder

    # ------------------------------------------------------------------ #
    def compress(self, query: str, chunks: Sequence[ScoredChunk]) -> list[ScoredChunk]:
        """Compress each chunk, then enforce the global context budget."""
        if not self.config.enabled or not chunks:
            return list(chunks)[: len(chunks)] if not chunks else self._budget(list(chunks))

        compressed: list[ScoredChunk] = []
        for scored in chunks:
            original = scored.chunk.context_text
            kept = self._compress_text(query, original)
            if kept and len(kept) < len(original):
                # Copy so the stored chunk keeps its full text for citations.
                clone = ScoredChunk(
                    chunk=_shallow_copy_with_text(scored, kept),
                    score=scored.score,
                    dense_score=scored.dense_score,
                    sparse_score=scored.sparse_score,
                    fused_score=scored.fused_score,
                    rerank_score=scored.rerank_score,
                    retriever=scored.retriever,
                )
                compressed.append(clone)
            else:
                compressed.append(scored)

        return self._budget(compressed)

    # ------------------------------------------------------------------ #
    def _compress_text(self, query: str, text: str) -> str:
        """Keep the sentences of ``text`` most relevant to ``query``."""
        sentences = split_sentences(text)
        if len(sentences) <= 2:
            return text

        scores = self._score_sentences(query, sentences)
        threshold = self.config.sentence_threshold
        keep = [i for i, s in enumerate(scores) if s >= threshold]

        # Always keep a minimum fraction so compression cannot gut a chunk.
        minimum = max(1, int(len(sentences) * self.config.min_keep_ratio))
        if len(keep) < minimum:
            keep = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[:minimum]

        keep = sorted(set(keep))
        if len(keep) == len(sentences):
            return text
        return " ".join(sentences[i] for i in keep)

    def _score_sentences(self, query: str, sentences: Sequence[str]) -> list[float]:
        """Cosine relevance per sentence, with a lexical-overlap fallback."""
        if self.embedder is not None:
            try:
                import numpy as np

                query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
                matrix = np.asarray(
                    self.embedder.embed_documents(list(sentences)), dtype=np.float32
                )
                query_vector /= max(float(np.linalg.norm(query_vector)), 1e-8)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                matrix = matrix / np.clip(norms, 1e-8, None)
                return (matrix @ query_vector).tolist()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Embedding compression failed (%s); using lexical overlap.", exc)

        query_terms = set(tokenize(query))
        if not query_terms:
            return [1.0] * len(sentences)
        return [
            len(query_terms & set(tokenize(s))) / len(query_terms)
            for s in sentences
        ]

    def _budget(self, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        """Drop trailing chunks once the total character budget is exhausted."""
        budget = self.config.max_context_chars
        if budget <= 0:
            return chunks
        used = 0
        kept: list[ScoredChunk] = []
        for scored in chunks:
            length = len(scored.chunk.context_text)
            if used + length > budget and kept:
                break
            kept.append(scored)
            used += length
        if len(kept) < len(chunks):
            logger.debug("Context budget trimmed %d -> %d chunks", len(chunks), len(kept))
        return kept


def _shallow_copy_with_text(scored: ScoredChunk, text: str):
    """Clone a chunk with replaced text, leaving the indexed original intact."""
    from dataclasses import replace

    chunk = scored.chunk
    # parent_text is what context_text returns when set, so update whichever
    # field is actually being displayed.
    if chunk.parent_text:
        return replace(chunk, parent_text=text)
    return replace(chunk, text=text)
