"""Pydantic request/response models for the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    """One prior conversation turn."""

    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=20_000)


class AskRequest(BaseModel):
    """A question for the RAG pipeline."""

    question: str = Field(..., min_length=1, max_length=4000)
    # "level" is the original field name; "mode" is the new one. Both accepted.
    mode: str = Field(default="College", max_length=64)
    level: str | None = Field(default=None, max_length=64, deprecated=True)
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)
    filters: dict[str, Any] | None = None

    def resolved_mode(self) -> str:
        """Prefer ``mode`` but honour the legacy ``level`` field."""
        return self.level or self.mode


class CitationModel(BaseModel):
    marker: str
    document: str
    page: int | None = None
    section: str | None = None
    chunk_id: str = ""
    confidence: float = 0.0
    snippet: str = ""


class ContextModel(BaseModel):
    text: str
    document: str
    page: int | None = None
    section: str | None = None
    chunk_id: str = ""
    score: float = 0.0
    confidence: float = 0.0
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None
    retriever: str = ""


class AskResponse(BaseModel):
    """The pipeline's answer."""

    answer: str
    citations: list[CitationModel] = Field(default_factory=list)
    contexts: list[ContextModel] = Field(default_factory=list)
    question: str = ""
    rewritten_question: str | None = None
    mode: str = ""
    grounded: bool = True
    request_id: str = ""
    trace: dict[str, Any] = Field(default_factory=dict)


class IngestURLRequest(BaseModel):
    url: str = Field(..., max_length=2048)


class IngestPathRequest(BaseModel):
    path: str = Field(..., max_length=4096)
    recursive: bool = True


class IngestResponse(BaseModel):
    ok: bool
    source: str
    document_id: str = ""
    filename: str = ""
    chunks: int = 0
    pages: int | None = None
    chars: int = 0
    duration_ms: float = 0.0
    skipped: bool = False
    error: str | None = None


class BatchIngestResponse(BaseModel):
    results: list[IngestResponse]
    total_chunks: int = 0
    succeeded: int = 0
    failed: int = 0


class HealthResponse(BaseModel):
    status: str
    chunks: int
    documents: int
    components: dict[str, Any]
    config: dict[str, Any]


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    embedding_model: str
    vector_backend: str
    supported_formats: list[str]
    detail: list[dict[str, Any]]


class ModeInfo(BaseModel):
    key: str
    label: str
    description: str
