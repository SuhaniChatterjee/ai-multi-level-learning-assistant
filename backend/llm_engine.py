"""Backwards-compatibility shim for the original LLM module.

The original called the HuggingFace Inference API directly, which required a
network connection and an API token. Generation now goes through the pluggable
provider layer in :mod:`backend.llm`, which prefers a local model and falls back
across providers — so the default path needs no token and no network.

``generate_response`` and ``rephrase_question`` keep their original signatures.
"""

from __future__ import annotations

from typing import Any, Sequence

from backend.llm.base import Message
from backend.utils.observability import get_logger

logger = get_logger(__name__)

__all__ = ["generate_response", "get_chat_model", "rephrase_question"]


def _llm():
    from backend.pipelines.app import get_app

    return get_app().llm


def get_chat_model():
    """Return the active LLM provider.

    The original returned a LangChain ``ChatHuggingFace``; it now returns a
    provider object exposing ``generate`` / ``stream``.
    """
    return _llm()


def generate_response(prompt: str, chat_history: Sequence[dict[str, Any]] | None = None) -> str:
    """Generate an answer for a fully built prompt."""
    messages: list[Message] = []
    for turn in chat_history or []:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append(Message(role=role, content=content))  # type: ignore[arg-type]
    messages.append(Message(role="user", content=prompt))

    result = _llm().generate(messages)
    if result.error:
        return f"[Error] LLM generation failed: {result.error}"
    return result.text


def rephrase_question(chat_history: Sequence[dict[str, Any]], current_question: str) -> str:
    """Rewrite a follow-up into a standalone question.

    Now delegated to :class:`~backend.pipelines.query_transform.QueryTransformer`,
    which validates the rewrite and falls back to the original question when the
    model returns something degenerate.
    """
    if not chat_history:
        return current_question
    from backend.pipelines.query_transform import QueryTransformer
    from backend.pipelines.app import get_app

    app = get_app()
    transformer = QueryTransformer(app.config.query_transform, app.llm)
    return transformer.rewrite(current_question, list(chat_history))
