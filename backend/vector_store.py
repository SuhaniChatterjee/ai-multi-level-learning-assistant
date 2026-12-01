"""Backwards-compatibility shim for the original FAISS vector-store module.

The original stored a flat list of strings in a FAISS index plus a pickled
sidecar. That had three problems this shim's replacement fixes:

* chunks carried no metadata, so citations were impossible;
* ``pickle`` on disk is an arbitrary-code-execution risk if the file is
  swapped;
* every search reloaded the whole index from disk.

The functions below keep their original signatures but delegate to the shared
:class:`~backend.pipelines.app.Application`, which holds a persistent, metadata-
aware store. New code should use :mod:`backend.vectorstore` directly.
"""

from __future__ import annotations

from backend.utils.observability import get_logger
from backend.utils.types import Chunk, stable_id

logger = get_logger(__name__)

__all__ = ["create_vector_store", "load_vector_store", "search_vector_store"]


def _store():
    from backend.pipelines.app import get_app

    return get_app().store


def create_vector_store(chunks: list[str]):
    """Embed and index a list of raw text chunks.

    Returns the underlying store rather than a raw FAISS index, since the
    backend is now configurable.
    """
    if not chunks:
        raise ValueError("No chunks provided to create the vector store.")

    from backend.pipelines.app import get_app

    app = get_app()
    objects = [
        Chunk(
            chunk_id=stable_id("legacy", str(i), text[:200]),
            document_id="legacy",
            text=text,
            filename="uploaded_document",
            source="legacy_api",
            chunk_index=i,
        )
        for i, text in enumerate(chunks)
    ]
    app.store.add(objects, app.embedder.embed_documents(chunks))
    app.store.persist()
    app.refresh()
    return app.store


def load_vector_store():
    """Return ``(store, chunk_texts)``.

    Raises ``FileNotFoundError`` when nothing is indexed, matching the original
    contract that callers depend on.
    """
    store = _store()
    if store.count() == 0:
        raise FileNotFoundError(
            "Vector store is empty. Ingest a document before querying."
        )
    return store, [c.text for c in store.get_all()]


def search_vector_store(query: str, top_k: int = 3) -> list[str]:
    """Return the ``top_k`` most relevant chunk texts for a query.

    Now uses hybrid retrieval (dense + BM25 with RRF fusion) rather than pure
    dense search, so exact-keyword queries work far better than before.
    """
    from backend.pipelines.app import get_app

    app = get_app()
    if app.store.count() == 0:
        raise FileNotFoundError(
            "Vector store is empty. Ingest a document before querying."
        )
    return [s.chunk.text for s in app.pipeline.retriever.retrieve(query, top_k)][:top_k]
