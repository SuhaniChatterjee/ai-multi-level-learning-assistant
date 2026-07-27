"""Retrieval package: BM25, dense, hybrid and RRF fusion."""

from backend.retriever.bm25 import BM25Index
from backend.retriever.fusion import RankedList, deduplicate, reciprocal_rank_fusion
from backend.retriever.hybrid import (
    DenseRetriever,
    HybridRetriever,
    Retriever,
    SparseRetriever,
)

__all__ = [
    "BM25Index",
    "DenseRetriever",
    "HybridRetriever",
    "RankedList",
    "Retriever",
    "SparseRetriever",
    "deduplicate",
    "reciprocal_rank_fusion",
]
