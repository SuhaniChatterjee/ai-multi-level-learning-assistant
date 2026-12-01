"""Hosted chat model through LangChain (OpenAI-compatible API, Gemini default).

Why this exists
---------------
A free 1 GB container cannot hold a local LLM, so the deployed demo used to run
in extractive mode: answers were stitched together from source sentences. That
is grounded, but it cannot *adapt* an explanation, which is the whole point of
the difficulty levels (ELI5 ... Interview). A hosted model fixes that while the
container stays small: generation happens behind an HTTPS call.

Generation goes through LangChain's ``ChatOpenAI`` chat model pointed at any
OpenAI-compatible endpoint. The default is Google Gemini's OpenAI-compatible
endpoint, whose free tier needs only an API key; Groq, OpenRouter, a vLLM
server or OpenAI itself work by changing ``api_base_url`` / ``api_model``.

The key is read from the environment (``GEMINI_API_KEY`` or ``LLM_API_KEY``;
on Streamlit Cloud, top-level secrets are mirrored into the environment) and is
never logged. Retrieval, citations and the groundedness gate are unchanged: if
the hosted model fails or produces an unsupported answer, the pipeline still
falls back to an extractive, cited answer.
"""

from __future__ import annotations

import os
import time
from typing import Any, Iterator, Sequence

from backend.config.settings import LLMConfig
from backend.llm.base import GenerationResult, LLMError, Message
from backend.utils.observability import get_logger

logger = get_logger(__name__)

API_KEY_ENV_VARS = ("LLM_API_KEY", "GEMINI_API_KEY")


def hosted_api_key() -> str | None:
    """The first configured hosted-LLM API key, if any."""
    for name in API_KEY_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def to_langchain_messages(messages: Sequence[Message]) -> list:
    """Convert pipeline messages to LangChain message objects."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    mapping = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
    return [mapping[m.role](content=m.content) for m in messages]


class HostedChatProvider:
    """LangChain ``ChatOpenAI`` against an OpenAI-compatible chat API."""

    name = "hosted"

    def __init__(self, config: LLMConfig | None = None, api_key: str | None = None,
                 chat_model: Any = None) -> None:
        self.config = config or LLMConfig()
        self.base_url = self.config.api_base_url.rstrip("/")
        self.model = self.config.api_model
        self._api_key = api_key
        self._chat_model = chat_model   # injectable for tests

    @property
    def api_key(self) -> str | None:
        return self._api_key or hosted_api_key()

    def is_available(self) -> bool:
        """Configured with a key. Not probed over the network: a request that
        fails later returns an error result and the pipeline falls back."""
        return bool(self.api_key)

    # ------------------------------------------------------------------ #
    def _model(self, overrides: dict[str, Any]):
        """The LangChain chat model, bound to this request's decoding params."""
        if self._chat_model is None:
            key = self.api_key
            if not key:
                raise LLMError(
                    "No hosted LLM API key configured. Set GEMINI_API_KEY (or LLM_API_KEY)."
                )
            from langchain_openai import ChatOpenAI

            self._chat_model = ChatOpenAI(
                model=self.model,
                base_url=self.base_url,
                api_key=key,
                temperature=self.config.temperature,
                max_tokens=self.config.max_new_tokens,
                timeout=self.config.request_timeout_s,
                max_retries=1,
            )
        return self._chat_model.bind(
            temperature=float(overrides.get("temperature", self.config.temperature)),
            max_tokens=int(overrides.get("max_new_tokens", self.config.max_new_tokens)),
        )

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        start = time.perf_counter()
        try:
            response = self._model(overrides).invoke(to_langchain_messages(messages))
            usage = getattr(response, "usage_metadata", None) or {}
            finish = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
            return GenerationResult(
                text=str(response.content or "").strip(),
                provider=self.name,
                model=self.model,
                prompt_tokens=usage.get("input_tokens"),
                completion_tokens=usage.get("output_tokens"),
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                truncated=finish == "length",
            )
        except Exception as exc:  # noqa: BLE001 - never fail the request
            logger.error("Hosted LLM generation failed: %s", type(exc).__name__)
            return GenerationResult(
                text="", provider=self.name, model=self.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=f"{type(exc).__name__}: {_redact(str(exc), self.api_key)}",
            )

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        try:
            for chunk in self._model(overrides).stream(to_langchain_messages(messages)):
                token = getattr(chunk, "content", "")
                if token:
                    yield str(token)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Hosted LLM streaming failed: %s", type(exc).__name__)
            raise LLMError(_redact(str(exc), self.api_key)) from exc


def _redact(text: str, secret: str | None) -> str:
    """Strip the API key from provider error text before it is logged or shown."""
    text = text[:300]
    return text.replace(secret, "***") if secret else text
