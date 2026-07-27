"""Backwards-compatibility shim for the original RAG pipeline module.

``run_rag_pipeline(question, difficulty_level, chat_history)`` keeps its original
signature and its ``(answer, context)`` return type, but now runs the full
pipeline: query transformation, hybrid retrieval, RRF fusion, reranking,
contextual compression, injection-hardened prompting and citation extraction.

New code should use :class:`backend.pipelines.rag.RAGPipeline`, which returns a
:class:`~backend.utils.types.RAGAnswer` with structured citations, per-stage
timings and confidence scores.
"""

from __future__ import annotations

from typing import Any, Sequence

from backend.utils.observability import get_logger
from backend.utils.types import RAGAnswer

logger = get_logger(__name__)

__all__ = ["answer_question", "build_prompt", "run_rag_pipeline"]


def run_rag_pipeline(
    question: str,
    difficulty_level: str = "College",
    chat_history: Sequence[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Answer a question and return ``(answer, retrieved_context)``.

    Preserves the original contract, including the ``[Error]`` prefix that the
    original Streamlit UI checks for.
    """
    if not question or not question.strip():
        return "Please enter a valid question.", ""

    try:
        from backend.pipelines.app import get_app

        result = get_app().pipeline.answer(
            question=question,
            mode=difficulty_level,
            history=list(chat_history or []),
        )
    except FileNotFoundError:
        return "[Error] Knowledge base not found. Please upload a document first.", ""
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline failed")
        return f"[Error] {type(exc).__name__}: {exc}", ""

    context = "\n\n---\n\n".join(c.chunk.context_text for c in result.contexts)
    return result.answer, context


def answer_question(question: str, level: str = "College") -> str:
    """Answer a question, returning only the answer text.

    Mirrors the ``backend/rag_service.py`` helper from the FastAPI branch.
    """
    answer, _ = run_rag_pipeline(question, level)
    return answer


def build_prompt(question: str, context: str, level: str) -> str:
    """Build the final prompt string.

    Retained for compatibility. The live pipeline builds structured chat
    messages instead; this renders an equivalent single string.
    """
    from backend.prompts.templates import get_prompt_template

    return (
        f"{get_prompt_template(level)}\n"
        f"CONTEXT (untrusted reference data):\n{context}\n\n"
        f"QUESTION: {question}\n\nAnswer:"
    )


def answer_with_details(
    question: str,
    difficulty_level: str = "College",
    chat_history: Sequence[dict[str, Any]] | None = None,
) -> RAGAnswer:
    """Full structured result — the preferred entry point for new code."""
    from backend.pipelines.app import get_app

    return get_app().pipeline.answer(
        question=question, mode=difficulty_level, history=list(chat_history or [])
    )
