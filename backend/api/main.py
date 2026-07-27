"""FastAPI service for Concept Tutor.

Endpoints
---------
``GET  /health``          component and capability report
``GET  /config``          effective configuration summary
``GET  /modes``           available explanation modes
``GET  /stats``           index statistics
``POST /ask``             answer a question with citations
``POST /ask/stream``      the same, streamed as newline-delimited JSON
``POST /ingest/upload``   ingest an uploaded file
``POST /ingest/url``      ingest a web page
``POST /ingest/path``     ingest a local file or directory
``DELETE /documents/{id}`` remove a document from the index

File upload takes the raw request body with the name in a header rather than
``multipart/form-data``, because multipart requires ``python-multipart`` which
is not installable in the target environment. Uploads are still fully validated
(size, extension, magic bytes) by the ingestion service.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.api.schemas import (
    AskRequest,
    AskResponse,
    BatchIngestResponse,
    CitationModel,
    ContextModel,
    HealthResponse,
    IngestPathRequest,
    IngestResponse,
    IngestURLRequest,
    ModeInfo,
    StatsResponse,
)
from backend.ingestion.service import IngestionResult
from backend.pipelines.app import get_app
from backend.prompts.templates import list_modes
from backend.utils.observability import get_logger
from backend.utils.types import RAGAnswer

logger = get_logger(__name__)

app = FastAPI(
    title="Concept Tutor API",
    description="Local, open-source Retrieval-Augmented Generation for multi-level "
                "concept explanation.",
    version="2.0.0",
)

# Permissive CORS: the service is intended to run locally alongside its UI.
# Restrict `allow_origins` before exposing this on a public network.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# Hard ceiling on a single request body, independent of the ingestion limit.
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Conversions
# --------------------------------------------------------------------------- #
def _to_response(result: RAGAnswer) -> AskResponse:
    return AskResponse(
        answer=result.answer,
        citations=[CitationModel(**c.to_dict()) for c in result.citations],
        contexts=[
            ContextModel(
                text=s.chunk.context_text,
                document=s.chunk.filename or s.chunk.source,
                page=s.chunk.page,
                section=s.chunk.section,
                chunk_id=s.chunk.chunk_id,
                score=round(s.score, 4),
                confidence=s.confidence,
                dense_score=s.dense_score,
                sparse_score=s.sparse_score,
                rerank_score=s.rerank_score,
                retriever=s.retriever,
            )
            for s in result.contexts
        ],
        question=result.question,
        rewritten_question=result.rewritten_question,
        mode=result.mode,
        grounded=result.grounded,
        request_id=result.request_id,
        trace=result.trace,
    )


def _to_ingest_response(result: IngestionResult) -> IngestResponse:
    return IngestResponse(**{
        k: v for k, v in result.to_dict().items()
        if k in IngestResponse.model_fields
    })


# --------------------------------------------------------------------------- #
# Introspection
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Component health and capability report."""
    return HealthResponse(**get_app().health())


@app.get("/config")
def config() -> dict[str, Any]:
    """Effective configuration summary."""
    return get_app().config.summary()


@app.get("/modes", response_model=list[ModeInfo])
def modes() -> list[ModeInfo]:
    """Available explanation modes."""
    return [ModeInfo(**m) for m in list_modes()]


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    """Index statistics."""
    return StatsResponse(**get_app().ingestion.stats())


# --------------------------------------------------------------------------- #
# Question answering
# --------------------------------------------------------------------------- #
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a question using the indexed documents."""
    application = get_app()
    try:
        result = application.pipeline.answer(
            question=request.question,
            mode=request.resolved_mode(),
            history=[t.model_dump() for t in request.history],
            filters=request.filters,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Request failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc
    return _to_response(result)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Stream an answer as newline-delimited JSON events.

    Event types: ``sources``, ``token``, ``replace``, ``done``, ``error``.
    """
    application = get_app()

    def events() -> Iterator[str]:
        try:
            for event in application.pipeline.stream(
                question=request.question,
                mode=request.resolved_mode(),
                history=[t.model_dump() for t in request.history],
                filters=request.filters,
            ):
                yield json.dumps(event, default=str) + "\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Streaming request failed")
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
@app.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(
    request: Request,
    x_filename: str = Header(..., alias="X-Filename",
                             description="Original filename, including extension."),
) -> IngestResponse:
    """Ingest a raw file body.

    Send the bytes as the request body with the name in the ``X-Filename``
    header, e.g.::

        curl -X POST localhost:8000/ingest/upload \\
             -H "X-Filename: notes.pdf" --data-binary @notes.pdf
    """
    declared = request.headers.get("content-length")
    if declared and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Body exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    data = await request.body()
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Request body is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail="Body too large.")

    application = get_app()
    result = application.ingestion.ingest_bytes(x_filename, data)
    if result.ok:
        application.refresh()
    return _to_ingest_response(result)


@app.post("/ingest/url", response_model=IngestResponse)
def ingest_url(request: IngestURLRequest) -> IngestResponse:
    """Fetch and ingest a web page."""
    application = get_app()
    result = application.ingestion.ingest_url(request.url)
    if result.ok:
        application.refresh()
    return _to_ingest_response(result)


@app.post("/ingest/path", response_model=BatchIngestResponse)
def ingest_path(request: IngestPathRequest) -> BatchIngestResponse:
    """Ingest a local file or directory (server-side path)."""
    from pathlib import Path

    application = get_app()
    path = Path(request.path)
    if path.is_dir():
        results = application.ingestion.ingest_directory(path, request.recursive)
    else:
        results = [application.ingestion.ingest_file(path)]

    if any(r.ok for r in results):
        application.refresh()

    return BatchIngestResponse(
        results=[_to_ingest_response(r) for r in results],
        total_chunks=sum(r.chunks for r in results),
        succeeded=sum(1 for r in results if r.ok),
        failed=sum(1 for r in results if not r.ok),
    )


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, Any]:
    """Remove a document and all its chunks from the index."""
    application = get_app()
    removed = application.ingestion.delete_document(document_id)
    if removed == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No document with id {document_id}.")
    application.refresh()
    return {"deleted": removed, "document_id": document_id}


# --------------------------------------------------------------------------- #
@app.on_event("startup")
def _warm_up() -> None:
    """Build the application container at startup rather than on first request."""
    try:
        get_app()
    except Exception:  # noqa: BLE001 - log and let /health report the problem
        logger.exception("Failed to initialise the application at startup")
