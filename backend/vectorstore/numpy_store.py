"""Dependency-free persistent vector store built on NumPy.

Why not FAISS by default? FAISS is excellent above roughly a million vectors,
but it is a compiled dependency that cannot be installed in every environment
(including this one). For the corpus sizes a personal tutor handles — thousands
to low hundreds of thousands of chunks — an exact brute-force cosine search over
a contiguous ``float32`` matrix is *faster* than an approximate index, because
it avoids graph traversal overhead and returns exact results.

Concretely: 100k chunks x 384 dims is a 150 MB matrix, and one query is a single
BLAS matrix-vector product — well under 50 ms on a laptop CPU.

Persistence format (both files live in ``store_dir/<collection>/``):

* ``vectors.npy``  — ``float32`` array, L2-normalised, one row per chunk
* ``chunks.jsonl`` — one JSON object per chunk, row-aligned with the matrix

The FAISS and Chroma backends in this package implement the same interface for
users who do have them installed.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.utils.observability import get_logger
from backend.utils.types import Chunk
from backend.vectorstore.base import matches_filters

logger = get_logger(__name__)


class NumpyVectorStore:
    """Exact cosine-similarity index with metadata filtering and persistence."""

    def __init__(self, store_dir: Path, collection: str = "concept_tutor",
                 metric: str = "cosine", persist_on_write: bool = True) -> None:
        self.dir = Path(store_dir) / collection
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vectors_path = self.dir / "vectors.npy"
        self.chunks_path = self.dir / "chunks.jsonl"
        self.metric = metric
        self.persist_on_write = persist_on_write

        self._vectors: np.ndarray | None = None       # (n, d) float32
        self._chunks: list[Chunk] = []
        self._index: dict[str, int] = {}              # chunk_id -> row
        self._lock = threading.RLock()
        self._dirty = False
        self._load()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if not (self.vectors_path.exists() and self.chunks_path.exists()):
            return
        try:
            vectors = np.load(self.vectors_path).astype(np.float32, copy=False)
            chunks: list[Chunk] = []
            with self.chunks_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        chunks.append(Chunk.from_dict(json.loads(line)))
            if len(chunks) != len(vectors):
                # Truncate to the common prefix rather than discarding the index.
                n = min(len(chunks), len(vectors))
                logger.warning(
                    "Vector store out of sync (%d vectors vs %d chunks); truncating to %d.",
                    len(vectors), len(chunks), n,
                )
                vectors, chunks = vectors[:n], chunks[:n]
            self._vectors = vectors
            self._chunks = chunks
            self._index = {c.chunk_id: i for i, c in enumerate(chunks)}
            logger.info("Loaded %d chunks from %s", len(chunks), self.dir)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.error("Could not load vector store (%s); starting empty.", exc)
            self._vectors, self._chunks, self._index = None, [], {}

    def persist(self) -> None:
        """Atomically write the index to disk."""
        with self._lock:
            if not self._dirty:
                return
            try:
                if self._vectors is None or len(self._chunks) == 0:
                    self.vectors_path.unlink(missing_ok=True)
                    self.chunks_path.unlink(missing_ok=True)
                    self._dirty = False
                    return
                # Write to temp files then rename, so a crash mid-write cannot
                # leave a half-written index behind.
                #
                # NOTE: np.save appends ".npy" to any path lacking that suffix,
                # so we hand it an open file handle instead of a path — otherwise
                # the temp file lands somewhere the rename below cannot find.
                tmp_vectors = self.dir / "vectors.tmp"
                tmp_chunks = self.dir / "chunks.tmp"
                with tmp_vectors.open("wb") as fh:
                    np.save(fh, self._vectors, allow_pickle=False)
                with tmp_chunks.open("w", encoding="utf-8") as fh:
                    for chunk in self._chunks:
                        fh.write(json.dumps(chunk.to_dict(), default=str) + "\n")
                tmp_vectors.replace(self.vectors_path)
                tmp_chunks.replace(self.chunks_path)
                self._dirty = False
                logger.debug("Persisted %d chunks to %s", len(self._chunks), self.dir)
            except OSError as exc:
                logger.error("Failed to persist vector store: %s", exc)

    # ------------------------------------------------------------------ #
    # Writes
    # ------------------------------------------------------------------ #
    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        """Insert or replace chunks (upsert by ``chunk_id``).

        Re-ingesting an unchanged document produces identical chunk ids, so this
        is idempotent — that is what makes incremental indexing safe.
        """
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError(f"Got {len(chunks)} chunks but {len(vectors)} vectors.")

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"Expected a 2-D vector array, got shape {matrix.shape}.")
        matrix = self._normalize(matrix)

        with self._lock:
            if self._vectors is not None and self._vectors.shape[1] != matrix.shape[1]:
                raise ValueError(
                    f"Embedding dimension changed ({self._vectors.shape[1]} -> "
                    f"{matrix.shape[1]}). Clear the store before switching models."
                )

            new_rows: list[np.ndarray] = []
            new_chunks: list[Chunk] = []
            for chunk, vector in zip(chunks, matrix):
                existing = self._index.get(chunk.chunk_id)
                if existing is not None:
                    self._vectors[existing] = vector  # type: ignore[index]
                    self._chunks[existing] = chunk
                else:
                    new_rows.append(vector)
                    new_chunks.append(chunk)

            if new_rows:
                stacked = np.vstack(new_rows).astype(np.float32)
                self._vectors = (
                    stacked if self._vectors is None
                    else np.vstack([self._vectors, stacked])
                )
                for offset, chunk in enumerate(new_chunks):
                    self._index[chunk.chunk_id] = len(self._chunks) + offset
                self._chunks.extend(new_chunks)

            self._dirty = True
            if self.persist_on_write:
                self.persist()
        logger.info("Indexed %d chunks (%d new, %d updated); total %d",
                    len(chunks), len(new_chunks), len(chunks) - len(new_chunks),
                    len(self._chunks))
        return len(chunks)

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document."""
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
            removed = len(self._chunks) - len(keep)
            if removed == 0:
                return 0
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if self._vectors is not None else None
            self._index = {c.chunk_id: i for i, c in enumerate(self._chunks)}
            self._dirty = True
            if self.persist_on_write:
                self.persist()
        logger.info("Deleted %d chunks for document %s", removed, document_id)
        return removed

    def clear(self) -> None:
        """Drop the entire index, on disk and in memory."""
        with self._lock:
            self._vectors, self._chunks, self._index = None, [], {}
            self._dirty = True
            self.persist()

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #
    def search(self, vector: Sequence[float], k: int,
               filters: dict[str, Any] | None = None) -> list[tuple[Chunk, float]]:
        """Exact nearest-neighbour search with optional metadata filtering."""
        with self._lock:
            if self._vectors is None or not self._chunks or k <= 0:
                return []

            query = self._normalize(np.asarray([vector], dtype=np.float32))[0]
            if query.shape[0] != self._vectors.shape[1]:
                logger.error("Query dimension %d != index dimension %d",
                             query.shape[0], self._vectors.shape[1])
                return []

            # Restrict the candidate set *before* scoring when filters are given.
            if filters:
                rows = [i for i, c in enumerate(self._chunks) if matches_filters(c, filters)]
                if not rows:
                    return []
                subset = self._vectors[rows]
            else:
                rows = None
                subset = self._vectors

            if self.metric == "l2":
                # Vectors are normalised, so L2 distance is a monotone function
                # of cosine similarity; negate to keep "higher is better".
                scores = -np.linalg.norm(subset - query, axis=1)
            else:
                scores = subset @ query

            top = min(k, scores.shape[0])
            # argpartition is O(n) vs O(n log n) for a full sort.
            candidates = np.argpartition(-scores, top - 1)[:top]
            candidates = candidates[np.argsort(-scores[candidates])]

            return [
                (self._chunks[rows[i] if rows is not None else int(i)], float(scores[i]))
                for i in candidates
            ]

    def get_all(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def get(self, chunk_id: str) -> Chunk | None:
        with self._lock:
            row = self._index.get(chunk_id)
            return self._chunks[row] if row is not None else None

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def documents(self) -> list[dict[str, Any]]:
        """Per-document summary for the UI and ``/stats``."""
        with self._lock:
            summary: dict[str, dict[str, Any]] = {}
            for chunk in self._chunks:
                entry = summary.setdefault(
                    chunk.document_id,
                    {"document_id": chunk.document_id, "filename": chunk.filename,
                     "source": chunk.source, "chunks": 0, "pages": set(),
                     "ingested_at": chunk.ingested_at},
                )
                entry["chunks"] += 1
                if chunk.page is not None:
                    entry["pages"].add(chunk.page)
            out = []
            for entry in summary.values():
                entry["pages"] = len(entry["pages"])
                out.append(entry)
            return sorted(out, key=lambda d: d["filename"])

    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        """L2-normalise rows so a dot product equals cosine similarity."""
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-8, None)
