"""Retrieval and generation metrics.

All metrics are computed locally — with set arithmetic, rank arithmetic, or the
embedding model already loaded. There is no LLM-judge API call, so running the
full evaluation suite costs nothing and works offline.

Retrieval metrics take a ranked list of retrieved chunk ids and a set of ids
known to be relevant. Generation metrics compare the answer against the context
that was actually supplied.
"""

from __future__ import annotations

import math
from typing import Sequence

from backend.utils.text import STOPWORDS, split_sentences, tokenize


# --------------------------------------------------------------------------- #
# Retrieval metrics
# --------------------------------------------------------------------------- #
def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the top-``k`` results that are relevant."""
    if k <= 0:
        return 0.0
    top = list(retrieved)[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant items found within the top ``k``."""
    if not relevant:
        return 1.0  # nothing to find; vacuously complete
    top = set(list(retrieved)[:k])
    return len(top & relevant) / len(relevant)


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant item appears in the top ``k``, else 0.0."""
    if not relevant:
        return 1.0
    return 1.0 if set(list(retrieved)[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant result (0.0 if none)."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: set[str]) -> float:
    """Mean of the precision values at each relevant hit."""
    if not relevant:
        return 1.0
    hits = 0
    total = 0.0
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalised Discounted Cumulative Gain with binary relevance.

    Rewards placing relevant results near the top, with logarithmic discounting.
    """
    if not relevant:
        return 1.0
    top = list(retrieved)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(top, start=1)
        if item in relevant
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(len(relevant), k) + 1)
    )
    return dcg / ideal if ideal else 0.0


# --------------------------------------------------------------------------- #
# Generation metrics
# --------------------------------------------------------------------------- #
def _content_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


def faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Fraction of the answer's sentences supported by the context.

    A sentence counts as supported when most of its content words appear in the
    supplied context. This is the practical, API-free analogue of RAGAS
    faithfulness: it catches sentences asserting terms that occur nowhere in the
    sources, which is the signature of a hallucination.
    """
    sentences = [s for s in split_sentences(answer) if len(s.split()) >= 4]
    if not sentences:
        return 1.0
    context_terms: set[str] = set()
    for context in contexts:
        context_terms |= _content_terms(context)
    if not context_terms:
        return 0.0

    supported = 0
    for sentence in sentences:
        terms = _content_terms(sentence)
        if not terms:
            supported += 1
            continue
        if len(terms & context_terms) / len(terms) >= 0.6:
            supported += 1
    return supported / len(sentences)


def answer_relevancy(answer: str, question: str, embedder=None) -> float:
    """How well the answer addresses the question.

    Uses embedding cosine similarity when an embedder is supplied, and falls
    back to content-word overlap otherwise.
    """
    if not answer.strip() or not question.strip():
        return 0.0

    if embedder is not None:
        try:
            import numpy as np

            vectors = np.asarray(
                embedder.embed_documents([question, answer]), dtype=np.float32
            )
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.clip(norms, 1e-8, None)
            return float(max(0.0, vectors[0] @ vectors[1]))
        except Exception:  # noqa: BLE001 - fall through to lexical
            pass

    question_terms = _content_terms(question)
    if not question_terms:
        return 0.0
    return len(question_terms & _content_terms(answer)) / len(question_terms)


def context_precision(contexts: Sequence[str], question: str, embedder=None) -> float:
    """Fraction of retrieved contexts that are actually relevant.

    Measures how much of the context window was usefully spent — low values mean
    the retriever is padding the prompt with noise.
    """
    if not contexts:
        return 0.0
    scores = [answer_relevancy(context, question, embedder) for context in contexts]
    threshold = 0.3 if embedder is not None else 0.15
    return sum(1 for s in scores if s >= threshold) / len(scores)


def groundedness_score(answer: str, contexts: Sequence[str]) -> float:
    """Fraction of the answer's content words present in the context."""
    terms = _content_terms(answer)
    if not terms:
        return 1.0
    context_terms: set[str] = set()
    for context in contexts:
        context_terms |= set(tokenize(context))
    if not context_terms:
        return 0.0
    return len(terms & context_terms) / len(terms)


def aggregate(values: Sequence[float]) -> float:
    """Mean of a metric across the dataset."""
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else 0.0
