"""Optional FAISS and Chroma backends.

Neither package is installed by default here, so both are imported lazily and
the factory falls back to the NumPy store with a warning. They exist so that
scaling past a few hundred thousand chunks is a one-line config change rather
than a rewrite.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Sequence

from backend.utils.observability import get_logger
from backend.utils.types import Chunk
from backend.vectorstore.base import matches_filters

logger = get_logger(__name__)


class FaissVectorStore:
    """FAISS-backed store using ``IndexFlatIP`` over normalised vectors.

    Metadata filtering is applied post-hoc by over-fetching, since FAISS has no
    native filter support. The over-fetch factor is deliberately generous.
    """

    OVERFETCH = 8

    def __init__(self, store_dir: Path, collection: str = "concept_tutor",
                 metric: str = "cosine", persist_on_write: bool = True) -> None:
        try:
            # Import order matters. faiss-cpu and PyTorch each bundle their own
            # OpenMP runtime; if faiss loads first, the first torch encode in
            # the same process segfaults (reproduced on macOS: the app hung
            # while embedding, then crashed with exit 139). Loading torch first
            # lets faiss reuse the runtime that is already initialised.
            try:
                import torch  # noqa: F401
            except ImportError:
                pass
            import faiss  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("faiss-cpu is not installed.") from exc
        import numpy as np

        self._faiss = faiss
        self._np = np
        self.dir = Path(store_dir) / collection
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.faiss"
        self.chunks_path = self.dir / "chunks.jsonl"
        self.metric = metric
        self.persist_on_write = persist_on_write
        self._index = None
        self._chunks: list[Chunk] = []
        self._id_to_row: dict[str, int] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if not (self.index_path.exists() and self.chunks_path.exists()):
            return
        try:
            self._index = self._faiss.read_index(str(self.index_path))
            with self.chunks_path.open(encoding="utf-8") as fh:
                self._chunks = [Chunk.from_dict(json.loads(l)) for l in fh if l.strip()]
            self._id_to_row = {c.chunk_id: i for i, c in enumerate(self._chunks)}
            logger.info("Loaded FAISS index with %d chunks", len(self._chunks))
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not load FAISS index (%s); starting empty.", exc)
            self._index, self._chunks, self._id_to_row = None, [], {}

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        if not chunks:
            return 0
        matrix = self._normalize(self._np.asarray(vectors, dtype="float32"))
        with self._lock:
            # FAISS flat indexes cannot update in place; rebuild on any overlap.
            if any(c.chunk_id in self._id_to_row for c in chunks):
                return self._rebuild_with(chunks, matrix)
            if self._index is None:
                self._index = self._faiss.IndexFlatIP(matrix.shape[1])
            self._index.add(matrix)
            for offset, chunk in enumerate(chunks):
                self._id_to_row[chunk.chunk_id] = len(self._chunks) + offset
            self._chunks.extend(chunks)
            if self.persist_on_write:
                self.persist()
        return len(chunks)

    def _rebuild_with(self, chunks: Sequence[Chunk], matrix) -> int:
        """Rebuild the index, replacing chunks that already exist."""
        existing_vectors = (
            self._index.reconstruct_n(0, self._index.ntotal)
            if self._index is not None and self._index.ntotal else None
        )
        by_id: dict[str, tuple[Chunk, Any]] = {}
        if existing_vectors is not None:
            for chunk, vector in zip(self._chunks, existing_vectors):
                by_id[chunk.chunk_id] = (chunk, vector)
        for chunk, vector in zip(chunks, matrix):
            by_id[chunk.chunk_id] = (chunk, vector)

        self._chunks = [c for c, _ in by_id.values()]
        stacked = self._np.vstack([v for _, v in by_id.values()]).astype("float32")
        self._index = self._faiss.IndexFlatIP(stacked.shape[1])
        self._index.add(stacked)
        self._id_to_row = {c.chunk_id: i for i, c in enumerate(self._chunks)}
        if self.persist_on_write:
            self.persist()
        return len(chunks)

    def search(self, vector: Sequence[float], k: int,
               filters: dict[str, Any] | None = None) -> list[tuple[Chunk, float]]:
        with self._lock:
            if self._index is None or not self._chunks or k <= 0:
                return []
            query = self._normalize(self._np.asarray([vector], dtype="float32"))
            fetch = min(len(self._chunks), k * (self.OVERFETCH if filters else 1))
            scores, indices = self._index.search(query, fetch)
            out: list[tuple[Chunk, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._chunks):
                    continue
                chunk = self._chunks[int(idx)]
                if matches_filters(chunk, filters):
                    out.append((chunk, float(score)))
                if len(out) >= k:
                    break
            return out

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
            removed = len(self._chunks) - len(keep)
            if removed == 0:
                return 0
            vectors = self._index.reconstruct_n(0, self._index.ntotal)
            stacked = vectors[keep].astype("float32")
            self._chunks = [self._chunks[i] for i in keep]
            self._index = self._faiss.IndexFlatIP(stacked.shape[1])
            if len(stacked):
                self._index.add(stacked)
            self._id_to_row = {c.chunk_id: i for i, c in enumerate(self._chunks)}
            if self.persist_on_write:
                self.persist()
            return removed

    def get_all(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def count(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[dict[str, Any]]:
        from backend.vectorstore.numpy_store import NumpyVectorStore

        return NumpyVectorStore.documents(self)  # type: ignore[arg-type]

    def persist(self) -> None:
        try:
            if self._index is not None:
                self._faiss.write_index(self._index, str(self.index_path))
            with self.chunks_path.open("w", encoding="utf-8") as fh:
                for chunk in self._chunks:
                    fh.write(json.dumps(chunk.to_dict(), default=str) + "\n")
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to persist FAISS index: %s", exc)

    def clear(self) -> None:
        with self._lock:
            self._index, self._chunks, self._id_to_row = None, [], {}
            self.index_path.unlink(missing_ok=True)
            self.chunks_path.unlink(missing_ok=True)

    def _normalize(self, matrix):
        norms = self._np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / self._np.clip(norms, 1e-8, None)


class ChromaVectorStore:
    """ChromaDB-backed store with native persistence and metadata filtering."""

    def __init__(self, store_dir: Path, collection: str = "concept_tutor",
                 metric: str = "cosine", persist_on_write: bool = True) -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("chromadb is not installed.") from exc
        self._client = chromadb.PersistentClient(path=str(Path(store_dir) / "chroma"))
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine" if metric == "cosine" else "l2"}
        )

    @staticmethod
    def _to_metadata(chunk: Chunk) -> dict[str, Any]:
        """Chroma metadata values must be scalars."""
        data = chunk.to_dict()
        data.pop("text", None)
        data.pop("extra", None)
        return {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool))}

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[self._to_metadata(c) for c in chunks],
        )
        return len(chunks)

    def search(self, vector: Sequence[float], k: int,
               filters: dict[str, Any] | None = None) -> list[tuple[Chunk, float]]:
        where = {k_: v for k_, v in (filters or {}).items()
                 if isinstance(v, (str, int, float, bool))} or None
        result = self._collection.query(
            query_embeddings=[list(vector)], n_results=k, where=where
        )
        out: list[tuple[Chunk, float]] = []
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            payload = dict(meta or {})
            payload["chunk_id"] = cid
            payload["text"] = doc
            # Chroma returns cosine *distance*; convert to similarity.
            out.append((Chunk.from_dict(payload), 1.0 - float(dist)))
        return out

    def delete_document(self, document_id: str) -> int:
        before = self.count()
        self._collection.delete(where={"document_id": document_id})
        return before - self.count()

    def get_all(self) -> list[Chunk]:
        result = self._collection.get(include=["documents", "metadatas"])
        out = []
        for cid, doc, meta in zip(result.get("ids", []), result.get("documents", []),
                                  result.get("metadatas", [])):
            payload = dict(meta or {})
            payload["chunk_id"] = cid
            payload["text"] = doc
            out.append(Chunk.from_dict(payload))
        return out

    def count(self) -> int:
        return int(self._collection.count())

    def documents(self) -> list[dict[str, Any]]:
        from backend.vectorstore.numpy_store import NumpyVectorStore

        store = NumpyVectorStore.__new__(NumpyVectorStore)
        store._chunks = self.get_all()  # type: ignore[attr-defined]
        store._lock = threading.RLock()  # type: ignore[attr-defined]
        return NumpyVectorStore.documents(store)

    def persist(self) -> None:
        """Chroma's PersistentClient writes through; nothing to do."""

    def clear(self) -> None:
        ids = self._collection.get().get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
