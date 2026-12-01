"""Core domain types shared across the RAG pipeline.

Keeping these in one dependency-free module prevents circular imports between
ingestion, retrieval, reranking and generation.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_id(*parts: str) -> str:
    """Deterministic short id derived from the given parts.

    Used for chunk ids so that re-ingesting an unchanged document produces the
    same ids, which is what makes incremental indexing idempotent.
    """
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


@dataclass
class DocumentMetadata:
    """Provenance for an ingested source document."""

    document_id: str
    filename: str
    source: str                      # path, URL, or "upload:<name>"
    content_type: str                # "pdf", "docx", "html", ...
    ingested_at: str = field(default_factory=utc_now_iso)
    title: str | None = None
    num_pages: int | None = None
    num_chars: int = 0
    checksum: str = ""               # sha256 of raw text, for change detection
    summary: str | None = None       # extractive summary built at ingest time
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    """A retrievable unit of text plus everything needed to cite it."""

    chunk_id: str
    document_id: str
    text: str
    # --- citation fields ---
    filename: str = ""
    source: str = ""
    page: int | None = None
    heading: str | None = None       # nearest heading above this chunk
    section: str | None = None       # full heading breadcrumb, e.g. "A > B > C"
    chunk_index: int = 0             # ordinal within the document
    # --- parent/child ("small-to-big") retrieval ---
    parent_id: str | None = None
    parent_text: str | None = None
    # --- misc ---
    content_type: str = "text"       # "text", "table", "image_caption", "code"
    ingested_at: str = field(default_factory=utc_now_iso)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def citation_label(self) -> str:
        """Human-readable short reference, e.g. ``report.pdf p.4 § Methods``."""
        bits = [self.filename or self.source or self.document_id]
        if self.page is not None:
            bits.append(f"p.{self.page}")
        if self.heading:
            bits.append(f"§ {self.heading}")
        return " ".join(bits)

    @property
    def context_text(self) -> str:
        """Text the LLM should read — the parent when small-to-big is enabled."""
        return self.parent_text or self.text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ScoredChunk:
    """A chunk with retrieval scores attached at each pipeline stage."""

    chunk: Chunk
    score: float = 0.0                   # current/best score
    dense_score: float | None = None
    sparse_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    retriever: str = ""                  # which retriever surfaced it

    @property
    def confidence(self) -> float:
        """Normalised 0-1 confidence for display.

        Cross-encoder logits are unbounded, so we squash them; fused RRF scores
        are already small positives and get scaled instead.
        """
        if self.rerank_score is not None:
            # Logistic squash of the cross-encoder logit.
            import math

            return round(1.0 / (1.0 + math.exp(-self.rerank_score)), 4)
        if self.fused_score is not None:
            # RRF scores cluster well below 1; scale to a readable range.
            return round(min(1.0, self.fused_score * 30.0), 4)
        return round(max(0.0, min(1.0, self.score)), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "fused_score": self.fused_score,
            "rerank_score": self.rerank_score,
            "retriever": self.retriever,
            "confidence": self.confidence,
        }


@dataclass
class Citation:
    """A source reference emitted alongside an answer."""

    marker: str                    # "[1]"
    document: str
    page: int | None = None
    section: str | None = None
    chunk_id: str = ""
    confidence: float = 0.0
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RAGAnswer:
    """Everything the pipeline produces for one question."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    contexts: list[ScoredChunk] = field(default_factory=list)
    question: str = ""
    rewritten_question: str | None = None
    sub_queries: list[str] = field(default_factory=list)
    mode: str = ""
    grounded: bool = True
    trace: dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "rewritten_question": self.rewritten_question,
            "sub_queries": self.sub_queries,
            "mode": self.mode,
            "answer": self.answer,
            "grounded": self.grounded,
            "citations": [c.to_dict() for c in self.citations],
            "contexts": [c.to_dict() for c in self.contexts],
            "trace": self.trace,
        }
