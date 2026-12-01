"""Cross-encoder reranking with a dependency-free fallback.

Retrievers are *bi-encoders*: query and document are embedded independently, so
the model never sees them together and can only measure vector proximity. A
*cross-encoder* feeds ``[query, document]`` through a transformer jointly with
full attention between them, which is markedly more accurate — and far too slow
to run over the whole corpus. Hence the standard two-stage design:

    retrieve top-K cheaply (K≈20)  ->  rerank precisely  ->  keep top-N (N≈5)

Without PyTorch (the 1 GB deployment) the same cross-encoder runs on ONNX
Runtime (:mod:`backend.reranker.onnx_cross_encoder`). Only if neither can be
loaded (e.g. offline with no cached model) does :func:`build_reranker` degrade
to :class:`MMRReranker`, which reranks using the embeddings already computed
during retrieval and adds diversity via Maximal Marginal Relevance. That is
weaker than a cross-encoder but strictly better than no reranking, and the
pipeline never breaks.
"""

from __future__ import annotations

import functools
from typing import Protocol, Sequence

from backend.config.settings import RerankerConfig
from backend.embeddings.embedder import Embedder
from backend.utils.observability import get_logger
from backend.utils.types import ScoredChunk

logger = get_logger(__name__)


class Reranker(Protocol):
    """Reorders retrieved candidates by relevance to the query."""

    name: str

    def rerank(self, query: str, candidates: Sequence[ScoredChunk],
               top_n: int) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    """Joint query-document scoring with a sentence-transformers CrossEncoder."""

    name = "cross-encoder"

    def __init__(self, config: RerankerConfig | None = None, model=None) -> None:
        self.config = config or RerankerConfig()
        self._model = model   # pass a preloaded model to skip the lazy load

    @property
    def model(self):
        """Lazily load the cross-encoder."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder %s", self.config.model_name)
            self._model = CrossEncoder(self.config.model_name, max_length=512)
        return self._model

    def rerank(self, query: str, candidates: Sequence[ScoredChunk],
               top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        try:
            scores = self.model.predict(pairs, batch_size=self.config.batch_size,
                                        show_progress_bar=False)
        except Exception as exc:  # noqa: BLE001 - never fail the request
            logger.error("Cross-encoder scoring failed (%s); keeping fusion order.", exc)
            return list(candidates)[:top_n]

        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
            candidate.score = float(score)

        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        logger.debug("Cross-encoder reranked %d -> %d", len(candidates), min(top_n, len(ranked)))
        return ranked[:top_n]


class MMRReranker:
    """Embedding-similarity reranking with Maximal Marginal Relevance.

    MMR iteratively selects the candidate maximising::

        lambda * sim(query, d)  -  (1 - lambda) * max_{s in selected} sim(d, s)

    so each pick balances relevance against redundancy with what is already
    chosen. This matters for RAG: five near-identical chunks waste the context
    window, while five complementary ones let the model actually synthesise.
    """

    name = "mmr"

    def __init__(self, embedder: Embedder, config: RerankerConfig | None = None) -> None:
        self.embedder = embedder
        self.config = config or RerankerConfig()

    def rerank(self, query: str, candidates: Sequence[ScoredChunk],
               top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        try:
            import numpy as np

            query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
            doc_vectors = np.asarray(
                self.embedder.embed_documents([c.chunk.text for c in candidates]),
                dtype=np.float32,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("MMR reranking failed (%s); keeping fusion order.", exc)
            return list(candidates)[:top_n]

        query_vector /= max(float(np.linalg.norm(query_vector)), 1e-8)
        norms = np.linalg.norm(doc_vectors, axis=1, keepdims=True)
        doc_vectors = doc_vectors / np.clip(norms, 1e-8, None)

        relevance = doc_vectors @ query_vector
        similarity = doc_vectors @ doc_vectors.T
        lam = self.config.mmr_lambda

        selected: list[int] = []
        remaining = list(range(len(candidates)))
        while remaining and len(selected) < min(top_n, len(candidates)):
            if not selected:
                best = max(remaining, key=lambda i: relevance[i])
            else:
                best = max(
                    remaining,
                    key=lambda i: lam * relevance[i]
                    - (1 - lam) * max(similarity[i][j] for j in selected),
                )
            selected.append(best)
            remaining.remove(best)

        out: list[ScoredChunk] = []
        for rank, index in enumerate(selected):
            candidate = candidates[index]
            candidate.rerank_score = None      # not a cross-encoder logit
            candidate.score = float(relevance[index])
            out.append(candidate)
        logger.debug("MMR reranked %d -> %d (lambda=%.2f)", len(candidates), len(out), lam)
        return out


class NoOpReranker:
    """Passthrough used when reranking is disabled."""

    name = "none"

    def rerank(self, query: str, candidates: Sequence[ScoredChunk],
               top_n: int) -> list[ScoredChunk]:
        return list(candidates)[:top_n]


@functools.lru_cache(maxsize=4)
def _load_cross_encoder(model_name: str):
    """The loaded sentence-transformers CrossEncoder, or ``None``.

    Loaded once per process and reused by the reranker. (Probing availability
    by loading the model and then discarding it meant the first query paid for
    a second full load: ~4 s on a cold container.)
    """
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name, max_length=512)
    except Exception as exc:  # noqa: BLE001 - offline, missing model, etc.
        logger.warning(
            "Cross-encoder '%s' unavailable (%s). Falling back.",
            model_name, type(exc).__name__,
        )
        return None


def _cross_encoder_available(model_name: str) -> bool:
    """Whether the PyTorch cross-encoder can be loaded."""
    return _load_cross_encoder(model_name) is not None


def build_reranker(config: RerankerConfig, embedder: Embedder) -> Reranker:
    """Return the best reranker available in this environment.

    Preference: PyTorch cross-encoder -> ONNX cross-encoder (same model, no
    torch) -> MMR over the existing embeddings.
    """
    if not config.enabled:
        return NoOpReranker()
    backend = getattr(config, "backend", "auto")
    if backend in ("auto", "torch") and _cross_encoder_available(config.model_name):
        return CrossEncoderReranker(config, model=_load_cross_encoder(config.model_name))
    if backend in ("auto", "onnx"):
        from backend.reranker.onnx_cross_encoder import load_onnx_cross_encoder

        onnx_reranker = load_onnx_cross_encoder(config.model_name, config.batch_size)
        if onnx_reranker is not None:
            return onnx_reranker
    return MMRReranker(embedder, config)
