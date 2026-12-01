"""Dense, sparse and hybrid retrievers.

The hybrid retriever is the core retrieval component: it runs dense (semantic)
and sparse (lexical) search in parallel and fuses the results with RRF.

Why hybrid matters: dense retrieval understands paraphrase ("how does a network
learn?" -> "backpropagation adjusts weights") but reliably misses rare literal
tokens — product codes, error numbers, acronyms, function names — because those
are poorly represented in embedding space. BM25 nails exact tokens but is blind
to synonyms. Fusing the two covers both failure modes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, Sequence

from backend.config.settings import RetrievalConfig
from backend.embeddings.embedder import Embedder
from backend.retriever.bm25 import BM25Index
from backend.retriever.fusion import RankedList, deduplicate, reciprocal_rank_fusion
from backend.utils.observability import get_logger
from backend.utils.types import Chunk, ScoredChunk
from backend.vectorstore.base import VectorStore, matches_filters

logger = get_logger(__name__)


class Retriever(Protocol):
    """Anything that turns a query into scored chunks."""

    def retrieve(self, query: str, k: int,
                 filters: dict[str, Any] | None = None) -> list[ScoredChunk]: ...


class DenseRetriever:
    """Embedding similarity search over the vector store."""

    name = "dense"

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def raw(self, query: str, k: int,
            filters: dict[str, Any] | None = None) -> list[tuple[Chunk, float]]:
        """Ranked ``(chunk, similarity)`` pairs."""
        vector = self.embedder.embed_query(query)
        return self.store.search(vector, k, filters)

    def retrieve(self, query: str, k: int,
                 filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        return [
            ScoredChunk(chunk=c, score=s, dense_score=s, dense_rank=i, retriever=self.name)
            for i, (c, s) in enumerate(self.raw(query, k, filters), start=1)
        ]


class SparseRetriever:
    """BM25 keyword search.

    The index is rebuilt lazily whenever the underlying store's chunk count
    changes, so ingestion does not have to notify the retriever explicitly.
    """

    name = "sparse"

    def __init__(self, store: VectorStore, config: RetrievalConfig) -> None:
        self.store = store
        self.config = config
        self._index = BM25Index(k1=config.bm25_k1, b=config.bm25_b)
        self._indexed_count = -1

    def _ensure_index(self) -> None:
        current = self.store.count()
        if current != self._indexed_count:
            self._index.build(self.store.get_all())
            self._indexed_count = current

    def refresh(self) -> None:
        """Force a rebuild (called after ingestion)."""
        self._indexed_count = -1
        self._ensure_index()

    def raw(self, query: str, k: int,
            filters: dict[str, Any] | None = None) -> list[tuple[Chunk, float]]:
        self._ensure_index()
        if filters:
            # Over-fetch, then filter, so filtering does not starve the list.
            results = self._index.search(query, k * 5)
            return [(c, s) for c, s in results if matches_filters(c, filters)][:k]
        return self._index.search(query, k)

    def retrieve(self, query: str, k: int,
                 filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        return [
            ScoredChunk(chunk=c, score=s, sparse_score=s, sparse_rank=i, retriever=self.name)
            for i, (c, s) in enumerate(self.raw(query, k, filters), start=1)
        ]


class HybridRetriever:
    """Dense + sparse retrieval fused with Reciprocal Rank Fusion."""

    name = "hybrid"

    def __init__(self, store: VectorStore, embedder: Embedder,
                 config: RetrievalConfig | None = None) -> None:
        self.config = config or RetrievalConfig()
        self.store = store
        self.dense = DenseRetriever(store, embedder)
        self.sparse = SparseRetriever(store, self.config)

    def refresh(self) -> None:
        """Rebuild the sparse index after new documents are ingested."""
        self.sparse.refresh()

    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, k: int | None = None,
                 filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        """Retrieve and fuse. ``k`` is the per-retriever candidate count."""
        k = k or self.config.top_k
        if not self.config.hybrid_enabled:
            return self.dense.retrieve(query, k, filters)

        # Run both retrievers concurrently: dense is dominated by embedding
        # latency, sparse by CPU scoring, so they overlap well.
        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_future = pool.submit(self._safe, self.dense.raw, query, k, filters)
            sparse_future = pool.submit(self._safe, self.sparse.raw, query, k, filters)
            dense_results = dense_future.result()
            sparse_results = sparse_future.result()

        fused = reciprocal_rank_fusion(
            [
                RankedList("dense", dense_results, self.config.dense_weight),
                RankedList("sparse", sparse_results, self.config.sparse_weight),
            ],
            k=self.config.rrf_k,
        )
        fused = deduplicate(fused)
        if self.config.min_score > 0:
            fused = [f for f in fused if (f.fused_score or 0) >= self.config.min_score]

        logger.debug("hybrid: dense=%d sparse=%d fused=%d",
                     len(dense_results), len(sparse_results), len(fused))
        return fused

    def retrieve_multi(self, queries: Sequence[str], k: int | None = None,
                       filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        """Multi-query retrieval: fuse the results of several query variants.

        Each variant contributes its own ranked list, and RRF rewards chunks
        that several phrasings agree on — a strong signal of relevance.
        """
        queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
        if not queries:
            return []
        if len(queries) == 1:
            return self.retrieve(queries[0], k, filters)

        k = k or self.config.top_k
        lists: list[RankedList] = []
        with ThreadPoolExecutor(max_workers=min(8, len(queries) * 2)) as pool:
            futures = [
                (
                    query,
                    pool.submit(self._safe, self.dense.raw, query, k, filters),
                    pool.submit(self._safe, self.sparse.raw, query, k, filters),
                )
                for query in queries
            ]
            for position, (query, dense_future, sparse_future) in enumerate(futures):
                # The original query is weighted highest; variants contribute less.
                weight = 1.0 if position == 0 else 0.7
                lists.append(RankedList("dense", dense_future.result(),
                                        self.config.dense_weight * weight))
                if self.config.hybrid_enabled:
                    lists.append(RankedList("sparse", sparse_future.result(),
                                            self.config.sparse_weight * weight))
                else:
                    sparse_future.cancel()

        fused = deduplicate(reciprocal_rank_fusion(lists, k=self.config.rrf_k))
        logger.debug("multi-query: %d queries -> %d fused chunks", len(queries), len(fused))
        return fused

    # ------------------------------------------------------------------ #
    @staticmethod
    def _safe(fn, *args) -> list[tuple[Chunk, float]]:
        """Run a retriever, degrading to an empty list on failure.

        One retriever failing (a corrupt BM25 index, an embedding error) should
        degrade hybrid search to single-mode, not break the request.
        """
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001
            logger.error("Retriever %s failed: %s", getattr(fn, "__qualname__", fn), exc)
            return []
