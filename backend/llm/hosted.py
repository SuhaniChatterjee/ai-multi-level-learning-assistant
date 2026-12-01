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


# Model ids containing any of these are not general text chat models (or are
# unstable previews), so auto-selection skips them.
_EXCLUDED_MODEL_TERMS = (
    "lite", "image", "tts", "audio", "live", "embedding", "embed", "vision",
    "preview", "exp", "thinking", "learnlm", "aqa", "veo", "imagen",
)


def _version_key(model_id: str) -> tuple:
    """Sort key: numeric version parts, e.g. 'gemini-3.8-flash' -> (3, 8)."""
    import re

    numbers = re.findall(r"\d+(?:\.\d+)*", model_id)
    if not numbers:
        return (0,)
    return tuple(int(part) for part in numbers[0].split("."))


def pick_chat_model(model_ids: Sequence[str], family: str = "flash") -> str | None:
    """Choose the newest stable model of ``family`` from an endpoint's list."""
    cleaned = [m.split("/", 1)[1] if m.startswith("models/") else m for m in model_ids]
    candidates = [
        m for m in cleaned
        if family in m.lower() and not any(t in m.lower() for t in _EXCLUDED_MODEL_TERMS)
    ]
    if not candidates:
        return None
    # Newest version first; for equal versions prefer the shortest (canonical)
    # id over dated snapshots such as "-001".
    return sorted(candidates, key=lambda m: (_version_key(m), -len(m)), reverse=True)[0]


def list_models(base_url: str, api_key: str, timeout: float = 15.0) -> list[str]:
    """Model ids available to this key (OpenAI-compatible ``GET /models``)."""
    import requests

    response = requests.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    response.raise_for_status()
    return [item.get("id", "") for item in response.json().get("data", []) if item.get("id")]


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
        self._resolved = self.model != "auto"

    @property
    def api_key(self) -> str | None:
        return self._api_key or hosted_api_key()

    def is_available(self) -> bool:
        """Configured with a key. Not probed over the network: a request that
        fails later returns an error result and the pipeline falls back."""
        return bool(self.api_key)

    # ------------------------------------------------------------------ #
    def _resolve_model(self, key: str, force: bool = False) -> None:
        """Replace ``auto`` (or a model the endpoint reports missing) with the
        newest Flash model this key can use."""
        if self._resolved and not force:
            return
        try:
            chosen = pick_chat_model(list_models(self.base_url, key))
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Could not list models: {_redact(str(exc), key)}") from exc
        if not chosen:
            raise LLMError("The endpoint lists no usable chat model for this key.")
        if chosen != self.model:
            logger.info("Hosted LLM model resolved: %s -> %s", self.model, chosen)
        self.model = chosen
        self._resolved = True
        self._chat_model = None

    def _model(self, overrides: dict[str, Any]):
        """The LangChain chat model, bound to this request's decoding params."""
        if self._chat_model is None:
            key = self.api_key
            if not key:
                raise LLMError(
                    "No hosted LLM API key configured. Set GEMINI_API_KEY (or LLM_API_KEY)."
                )
            self._resolve_model(key)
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

    def _invoke(self, messages: Sequence[Message], overrides: dict[str, Any]):
        """Invoke once; if the endpoint says the model does not exist (it was
        retired or renamed), re-resolve against the live model list and retry."""
        try:
            return self._model(overrides).invoke(to_langchain_messages(messages))
        except Exception as exc:  # noqa: BLE001
            if not _is_model_not_found(exc) or not self.api_key:
                raise
            logger.warning("Model '%s' not found; re-resolving.", self.model)
            self._resolve_model(self.api_key, force=True)
            return self._model(overrides).invoke(to_langchain_messages(messages))

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        start = time.perf_counter()
        try:
            response = self._invoke(messages, overrides)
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


def _is_model_not_found(exc: Exception) -> bool:
    """A 404 / NotFound from the provider, i.e. the model id is not served."""
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    return "NotFound" in name or status == 404 or "404" in str(exc)[:200]


def _redact(text: str, secret: str | None) -> str:
    """Strip the API key from provider error text before it is logged or shown."""
    text = text[:300]
    return text.replace(secret, "***") if secret else text
