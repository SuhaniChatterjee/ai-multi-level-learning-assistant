"""Application container.

Builds the embedder, vector store, LLM, ingestion service and RAG pipeline once
and shares them. Model loading is expensive (hundreds of MB and several seconds),
so the API, the Streamlit UI and the CLI scripts all go through this to avoid
loading the same model repeatedly.
"""

from __future__ import annotations

import threading
from typing import Any

from backend.config.settings import AppConfig, get_config
from backend.embeddings.embedder import build_embedder
from backend.ingestion.service import IngestionService
from backend.llm import build_llm
from backend.pipelines.rag import RAGPipeline
from backend.utils.observability import get_logger, setup_logging
from backend.vectorstore import build_vector_store

logger = get_logger(__name__)


class Application:
    """Wires the components together and owns their lifecycle."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        setup_logging(self.config.observability.log_level, self.config.observability.json_logs)

        self.embedder = build_embedder(self.config.embedding, self.config.paths.cache_dir)
        self.store = build_vector_store(self.config.vector_store, self.config.paths.store_dir)
        self.llm = build_llm(self.config.llm)

        self.ingestion = IngestionService(self.config, self.embedder, self.store)
        self.pipeline = RAGPipeline(self.config, self.embedder, self.store, self.llm)

        logger.info(
            "Concept Tutor ready | embed=%s | store=%s(%d chunks) | llm=%s:%s | rerank=%s",
            self.config.embedding.model_name,
            self.config.vector_store.backend,
            self.store.count(),
            self.llm.name,
            self.llm.model,
            self.pipeline.reranker.name,
        )

    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        """Rebuild derived indexes after ingestion."""
        self.pipeline.refresh()

    def seed_if_empty(self) -> int:
        """Ingest the bundled demo documents when the index is empty.

        A freshly deployed instance has no persisted index (managed hosts give
        ephemeral storage), so without this the first visitor sees an empty app.
        Returns the number of chunks indexed.
        """
        if self.store.count() > 0:
            return 0
        seed_dir = self.config.paths.seed_dir
        if not seed_dir.is_dir() or not any(seed_dir.iterdir()):
            return 0

        logger.info("Index is empty; seeding from %s", seed_dir)
        results = self.ingestion.ingest_directory(seed_dir)
        total = sum(r.chunks for r in results if r.ok)
        if total:
            self.refresh()
            logger.info("Seeded %d chunks from %d documents", total,
                        sum(1 for r in results if r.ok))
        return total

    def health(self) -> dict[str, Any]:
        """Health and capability report for ``/health`` and the UI sidebar."""
        return {
            "status": "ok",
            "chunks": self.store.count(),
            "documents": len(self.store.documents()),
            "components": {
                "embedder": self.config.embedding.model_name,
                "embedding_dim": getattr(self.embedder, "dimension", None),
                "vector_store": self.config.vector_store.backend,
                "llm_provider": self.llm.name,
                "llm_model": self.llm.model,
                "llm_available": self.llm.is_available(),
                "reranker": self.pipeline.reranker.name,
                "hybrid_search": self.config.retrieval.hybrid_enabled,
            },
            "config": self.config.summary(),
        }


_APP: Application | None = None
_LOCK = threading.Lock()


def get_app(config: AppConfig | None = None) -> Application:
    """Return the shared :class:`Application`, building it on first use."""
    global _APP
    if _APP is None:
        with _LOCK:
            if _APP is None:
                _APP = Application(config)
    return _APP


def reset_app() -> None:
    """Drop the shared instance (used by tests)."""
    global _APP
    with _LOCK:
        _APP = None
