"""Vector store package and backend factory."""

from __future__ import annotations

from pathlib import Path

from backend.config.settings import VectorStoreConfig
from backend.utils.observability import get_logger
from backend.vectorstore.base import VectorStore, matches_filters
from backend.vectorstore.numpy_store import NumpyVectorStore

logger = get_logger(__name__)

__all__ = [
    "NumpyVectorStore",
    "VectorStore",
    "build_vector_store",
    "matches_filters",
]


def build_vector_store(config: VectorStoreConfig, store_dir: Path) -> VectorStore:
    """Instantiate the configured backend, falling back to NumPy.

    A missing optional dependency degrades to the always-available NumPy store
    rather than crashing the application at startup.
    """
    backend = config.backend

    if backend == "faiss":
        try:
            from backend.vectorstore.optional_stores import FaissVectorStore

            return FaissVectorStore(store_dir, config.collection, config.metric, config.persist)
        except ImportError:
            logger.warning("faiss-cpu not installed; falling back to the NumPy store.")

    elif backend == "chroma":
        try:
            from backend.vectorstore.optional_stores import ChromaVectorStore

            return ChromaVectorStore(store_dir, config.collection, config.metric, config.persist)
        except ImportError:
            logger.warning("chromadb not installed; falling back to the NumPy store.")

    return NumpyVectorStore(store_dir, config.collection, config.metric, config.persist)
