"""Okapi BM25 sparse retrieval, implemented from scratch.

``rank-bm25`` is not installed and cannot be added here, but BM25 is roughly
sixty lines of arithmetic, so we implement it directly. This also lets us build
an inverted index (``rank-bm25`` scores every document on every query, which is
O(N) per query); here only documents containing a query term are touched.

Scoring function
----------------
For query term ``q`` and document ``D``::

    score(D, q) = IDF(q) * ( f(q,D) * (k1 + 1) )
                           / ( f(q,D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(q) = ln( 1 + (N - n(q) + 0.5) / (n(q) + 0.5) )

where ``f(q,D)`` is term frequency, ``|D|`` document length, ``avgdl`` the mean
document length, ``N`` the corpus size and ``n(q)`` the document frequency.
The ``ln(1 + ...)`` form keeps IDF non-negative for terms appearing in more than
half the corpus, avoiding the negative scores of the classic formulation.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Sequence

from backend.utils.observability import get_logger
from backend.utils.text import tokenize
from backend.utils.types import Chunk

logger = get_logger(__name__)


class BM25Index:
    """In-memory inverted index with Okapi BM25 scoring."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_lengths: list[int] = []
        self._term_freqs: list[dict[str, int]] = []
        # term -> list of document indices containing it
        self._postings: dict[str, list[int]] = defaultdict(list)
        self._doc_freq: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    def build(self, chunks: Sequence[Chunk]) -> None:
        """(Re)build the index from scratch."""
        self._chunks = list(chunks)
        self._doc_lengths = []
        self._term_freqs = []
        self._postings = defaultdict(list)
        self._doc_freq = Counter()

        for index, chunk in enumerate(self._chunks):
            # Index the heading alongside the body: section titles carry strong
            # lexical signal for keyword queries.
            text = f"{chunk.heading or ''} {chunk.text}"
            tokens = tokenize(text)
            freqs = Counter(tokens)
            self._term_freqs.append(dict(freqs))
            self._doc_lengths.append(len(tokens))
            for term in freqs:
                self._postings[term].append(index)
                self._doc_freq[term] += 1

        total = sum(self._doc_lengths)
        self._avgdl = total / len(self._doc_lengths) if self._doc_lengths else 0.0
        self._compute_idf()
        logger.info("BM25 index built: %d chunks, %d unique terms, avgdl=%.1f",
                    len(self._chunks), len(self._postings), self._avgdl)

    def _compute_idf(self) -> None:
        n = len(self._chunks)
        self._idf = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freq.items()
        }

    # ------------------------------------------------------------------ #
    def search(self, query: str, k: int = 10) -> list[tuple[Chunk, float]]:
        """Return the top-``k`` chunks by BM25 score."""
        if not self._chunks:
            return []
        terms = tokenize(query)
        if not terms:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue  # term absent from the corpus
            for doc_index in self._postings[term]:
                freq = self._term_freqs[doc_index].get(term, 0)
                if not freq:
                    continue
                length = self._doc_lengths[doc_index]
                denominator = freq + self.k1 * (
                    1.0 - self.b + self.b * (length / self._avgdl if self._avgdl else 1.0)
                )
                scores[doc_index] += idf * (freq * (self.k1 + 1.0)) / denominator

        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(self._chunks[i], score) for i, score in ranked]

    # ------------------------------------------------------------------ #
    def count(self) -> int:
        return len(self._chunks)

    @property
    def is_empty(self) -> bool:
        return not self._chunks
