"""Ingestion service: load -> chunk -> embed -> index.

Owns the write path. Key production properties:

* **Validated** — every upload passes size, extension and magic-byte checks
  before a parser sees it.
* **Incremental** — chunk ids are derived from content, so re-ingesting an
  unchanged file is a no-op and re-ingesting a changed file replaces exactly the
  chunks that changed.
* **Batched** — embeddings are computed in batches with an on-disk cache.
* **Non-fatal** — one bad file in a directory does not abort the batch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from backend.config.settings import AppConfig
from backend.embeddings.embedder import Embedder
from backend.ingestion.base import LoaderError, LoadResult, make_document_id
from backend.ingestion.chunking import Chunker
from backend.ingestion.loaders import LoaderRegistry, WebLoader, default_registry
from backend.utils.observability import get_logger
from backend.utils.security import ValidationError, validate_upload
from backend.utils.text import split_sentences, truncate
from backend.utils.types import Chunk, DocumentMetadata
from backend.vectorstore.base import VectorStore

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    """Outcome of ingesting one source."""

    ok: bool
    source: str
    document_id: str = ""
    filename: str = ""
    chunks: int = 0
    pages: int | None = None
    chars: int = 0
    duration_ms: float = 0.0
    skipped: bool = False          # unchanged content, already indexed
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "source": self.source, "document_id": self.document_id,
            "filename": self.filename, "chunks": self.chunks, "pages": self.pages,
            "chars": self.chars, "duration_ms": self.duration_ms,
            "skipped": self.skipped, "error": self.error, "metadata": self.metadata,
        }


class IngestionService:
    """Coordinates loaders, the chunker, the embedder and the vector store."""

    def __init__(self, config: AppConfig, embedder: Embedder, store: VectorStore,
                 registry: LoaderRegistry | None = None) -> None:
        self.config = config
        self.embedder = embedder
        self.store = store
        self.registry = registry or default_registry(
            ocr_enabled=config.ingestion.ocr_enabled,
            ocr_language=config.ingestion.ocr_language,
        )
        # Semantic chunking needs the embedder; the chunker degrades without it.
        self.chunker = Chunker(config.chunking, embedder=embedder)
        self._web = WebLoader()
        # document_id -> checksum, for change detection.
        self._checksums: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def ingest_bytes(self, filename: str, data: bytes) -> IngestionResult:
        """Ingest an uploaded file from memory (the API and UI path)."""
        start = time.perf_counter()
        try:
            safe_name = validate_upload(
                filename, data,
                self.config.ingestion.allowed_extensions,
                self.config.ingestion.max_file_size_mb,
            )
        except ValidationError as exc:
            logger.warning("Rejected upload %r: %s", filename, exc)
            return IngestionResult(ok=False, source=filename, error=str(exc),
                                   duration_ms=_ms(start))

        upload_dir = self.config.paths.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / safe_name
        try:
            target.write_bytes(data)
        except OSError as exc:
            return IngestionResult(ok=False, source=filename,
                                   error=f"Could not save upload: {exc}",
                                   duration_ms=_ms(start))

        return self.ingest_file(target, source=f"upload:{safe_name}")

    def ingest_file(self, path: str | Path, source: str | None = None) -> IngestionResult:
        """Ingest a single file from disk."""
        start = time.perf_counter()
        path = Path(path)
        source = source or str(path)

        if not path.is_file():
            return IngestionResult(ok=False, source=source,
                                   error=f"File not found: {path}", duration_ms=_ms(start))

        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > self.config.ingestion.max_file_size_mb:
            return IngestionResult(
                ok=False, source=source, duration_ms=_ms(start),
                error=f"File is {size_mb:.1f} MB, exceeding the "
                      f"{self.config.ingestion.max_file_size_mb:.0f} MB limit.",
            )

        try:
            loader = self.registry.for_path(path)
            # document_id depends on content, so load first with a placeholder.
            result = loader.load(path, document_id="pending", source=source)
        except LoaderError as exc:
            logger.warning("Could not load %s: %s", path.name, exc)
            return IngestionResult(ok=False, source=source, filename=path.name,
                                   error=str(exc), duration_ms=_ms(start))
        except Exception as exc:  # noqa: BLE001 - a parser bug must not kill ingestion
            logger.exception("Unexpected error loading %s", path.name)
            return IngestionResult(ok=False, source=source, filename=path.name,
                                   error=f"{type(exc).__name__}: {exc}",
                                   duration_ms=_ms(start))

        return self._index(result, source, start)

    def ingest_url(self, url: str) -> IngestionResult:
        """Fetch and ingest a web page."""
        start = time.perf_counter()
        if not self.config.ingestion.allow_web_urls:
            return IngestionResult(ok=False, source=url,
                                   error="URL ingestion is disabled in config.",
                                   duration_ms=_ms(start))
        try:
            result = self._web.load_url(
                url,
                document_id="pending",
                timeout=self.config.ingestion.web_timeout_s,
                max_bytes=self.config.ingestion.web_max_bytes,
            )
        except (LoaderError, ValidationError) as exc:
            return IngestionResult(ok=False, source=url, error=str(exc),
                                   duration_ms=_ms(start))
        return self._index(result, url, start)

    def ingest_directory(self, directory: str | Path,
                         recursive: bool = True) -> list[IngestionResult]:
        """Ingest every supported file in a directory."""
        directory = Path(directory)
        if not directory.is_dir():
            return [IngestionResult(ok=False, source=str(directory),
                                    error=f"Not a directory: {directory}")]

        supported = self.registry.supported_extensions()
        paths = sorted(
            p for p in (directory.rglob("*") if recursive else directory.glob("*"))
            if p.is_file() and p.suffix.lower() in supported
        )
        if not paths:
            logger.warning("No supported files found in %s", directory)
            return []

        results = [self.ingest_file(p) for p in paths]
        ok = sum(1 for r in results if r.ok)
        logger.info("Ingested %d/%d files from %s (%d chunks)",
                    ok, len(results), directory, sum(r.chunks for r in results))
        return results

    def ingest_many(self, sources: Iterable[str | Path]) -> list[IngestionResult]:
        """Ingest a mixed list of paths and URLs."""
        results: list[IngestionResult] = []
        for source in sources:
            text = str(source)
            if text.startswith(("http://", "https://")):
                results.append(self.ingest_url(text))
            elif Path(text).is_dir():
                results.extend(self.ingest_directory(text))
            else:
                results.append(self.ingest_file(text))
        return results

    # ------------------------------------------------------------------ #
    def delete_document(self, document_id: str) -> int:
        """Remove a document from the index."""
        self._checksums.pop(document_id, None)
        return self.store.delete_document(document_id)

    def stats(self) -> dict[str, Any]:
        """Index statistics for ``/stats`` and the UI."""
        documents = self.store.documents()
        return {
            "documents": len(documents),
            "chunks": self.store.count(),
            "embedding_model": self.config.embedding.model_name,
            "vector_backend": self.config.vector_store.backend,
            "supported_formats": sorted(self.registry.supported_extensions()),
            "detail": documents,
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _index(self, result: LoadResult, source: str, start: float) -> IngestionResult:
        """Chunk, embed and write one loaded document."""
        metadata = result.metadata
        document_id = make_document_id(source, metadata.checksum)
        metadata.document_id = document_id

        if not result.blocks:
            return IngestionResult(ok=False, source=source, filename=metadata.filename,
                                   error="No text could be extracted.",
                                   duration_ms=_ms(start))

        if metadata.num_chars > self.config.ingestion.max_document_chars:
            return IngestionResult(
                ok=False, source=source, filename=metadata.filename, duration_ms=_ms(start),
                error=f"Document has {metadata.num_chars:,} characters, exceeding the "
                      f"{self.config.ingestion.max_document_chars:,} limit.",
            )

        # Incremental indexing: identical content is already indexed.
        if self._checksums.get(document_id) == metadata.checksum:
            logger.info("Skipping %s: unchanged since last ingest.", metadata.filename)
            return IngestionResult(ok=True, source=source, document_id=document_id,
                                   filename=metadata.filename, skipped=True,
                                   duration_ms=_ms(start))

        if self.config.ingestion.summarize_on_ingest:
            metadata.summary = _extractive_summary(result.full_text)

        chunks = self.chunker.chunk(result.blocks, metadata)
        if not chunks:
            return IngestionResult(ok=False, source=source, filename=metadata.filename,
                                   error="Document produced no usable chunks.",
                                   duration_ms=_ms(start))

        # Replace any previous version of this document before inserting.
        self.store.delete_document(document_id)

        try:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
        except Exception as exc:  # noqa: BLE001
            logger.exception("Embedding failed for %s", metadata.filename)
            return IngestionResult(ok=False, source=source, filename=metadata.filename,
                                   error=f"Embedding failed: {exc}", duration_ms=_ms(start))

        self.store.add(chunks, vectors)
        self.store.persist()
        self._checksums[document_id] = metadata.checksum

        return IngestionResult(
            ok=True, source=source, document_id=document_id, filename=metadata.filename,
            chunks=len(chunks), pages=metadata.num_pages, chars=metadata.num_chars,
            duration_ms=_ms(start),
            metadata={"title": metadata.title, "content_type": metadata.content_type,
                      "summary": metadata.summary},
        )


def _extractive_summary(text: str, max_sentences: int = 3, max_chars: int = 500) -> str:
    """Cheap lead-based summary stored on the document.

    Deliberately extractive: an abstractive summary from a small model risks
    introducing claims the document never made, which would poison retrieval.
    """
    sentences = split_sentences(text.strip())
    if not sentences:
        return ""
    return truncate(" ".join(sentences[:max_sentences]), max_chars)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
