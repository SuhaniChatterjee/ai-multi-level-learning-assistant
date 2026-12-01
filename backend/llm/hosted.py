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
    "omni", "transcribe", "robotics", "computer", "antigravity", "research",
    "banana", "customtools", "lyria",
)


def _version_key(model_id: str) -> tuple:
    """Sort key: numeric version parts, e.g. 'gemini-3.8-flash' -> (3, 8)."""
    import re

    numbers = re.findall(r"\d+(?:\.\d+)*", model_id)
    if not numbers:
        return (0,)
    return tuple(int(part) for part in numbers[0].split("."))


def rank_chat_models(model_ids: Sequence[str], family: str = "flash",
                     prefer_lite: bool = False) -> list[str]:
    """Usable chat models of ``family``, in the order to try them.

    Standard models first (newest version first), then the "lite" variants
    (newest first). Lite models are lower quality but are the most widely
    available on free tiers, so they make a good last resort when the newest
    model is overloaded or not offered to the key.
    """
    cleaned = [m.split("/", 1)[1] if m.startswith("models/") else m for m in model_ids]
    blocked = tuple(t for t in _EXCLUDED_MODEL_TERMS if t != "lite")

    def usable(m: str) -> bool:
        low = m.lower()
        return family in low and not any(t in low for t in blocked)

    def ordered(models: list[str]) -> list[str]:
        # Newest version first; for equal versions prefer the shortest
        # (canonical) id over dated snapshots such as "-001".
        return sorted(set(models), key=lambda m: (_version_key(m), -len(m)), reverse=True)

    standard = ordered([m for m in cleaned if usable(m) and "lite" not in m.lower()])
    lite = ordered([m for m in cleaned if usable(m) and "lite" in m.lower()])
    return lite + standard if prefer_lite else standard + lite


def pick_chat_model(model_ids: Sequence[str], family: str = "flash") -> str | None:
    """The first model :func:`rank_chat_models` would try, or ``None``."""
    ranked = rank_chat_models(model_ids, family)
    return ranked[0] if ranked and "lite" not in ranked[0].lower() else None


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
        self._injected = chat_model           # tests: always use this model
        self._clients: dict[str, Any] = {}    # one LangChain client per model id
        self._candidates: list[str] = [] if self.model == "auto" else [self.model]
        self._listed = False                  # fetched the endpoint's model list yet?
        self._needs_probe = False             # no model confirmed serving yet
        self._last_probe = 0.0

    @property
    def api_key(self) -> str | None:
        return self._api_key or hosted_api_key()

    def is_available(self) -> bool:
        """Configured with a key. Not probed over the network: a request that
        fails later returns an error result and the pipeline falls back."""
        return bool(self.api_key)

    # ------------------------------------------------------------------ #
    def _require_key(self) -> str:
        key = self.api_key
        if not key:
            raise LLMError(
                "No hosted LLM API key configured. Set GEMINI_API_KEY (or LLM_API_KEY)."
            )
        return key

    def _load_candidates(self) -> None:
        """Merge the endpoint's ranked model list into the candidates (once)."""
        if self._listed:
            return
        key = self._require_key()
        try:
            ranked = rank_chat_models(list_models(self.base_url, key),
                                      prefer_lite=self.config.api_prefer_lite)
        except Exception as exc:  # noqa: BLE001
            if self._candidates:
                logger.warning("Could not list models (%s); keeping %s.",
                               type(exc).__name__, self.model)
                self._listed = True
                return
            raise LLMError(f"Could not list models: {_redact(str(exc), key)}") from exc
        self._listed = True
        self._candidates += [m for m in ranked if m not in self._candidates]
        if not self._candidates:
            raise LLMError("The endpoint lists no usable chat model for this key.")
        if self.model == "auto":
            self._reprobe()

    def _reprobe(self) -> None:
        """Pick the first candidate that answers right now. If none does, keep
        the best-ranked one for this request and re-probe on a later request
        (after a cooldown) instead of staying stuck on a failing model."""
        self._last_probe = time.monotonic()
        chosen = self._first_responsive()
        self._needs_probe = chosen is None
        self.model = chosen or self._candidates[0]
        if chosen:
            logger.info("Hosted LLM model resolved: %s", self.model)
        else:
            logger.warning("No hosted model answered the probe; using %s for now and "
                           "re-probing later.", self.model)

    def _first_responsive(self) -> str | None:
        """The first candidate that answers a tiny test prompt quickly.

        Listed is not the same as servable: on free tiers the newest models are
        often "experiencing high demand" (503) or hang, while the Lite models
        answer at once. Probing once per process, best model first, picks the
        best model that is actually serving right now.
        """
        from langchain_core.messages import HumanMessage

        budget = max(1, int(self.config.api_max_probes))
        for model_id in self._candidates[:budget]:
            try:
                probe = self._build_chat_model(model_id, timeout=self.config.api_probe_timeout_s,
                                               max_tokens=8)
                probe.invoke([HumanMessage(content="Reply with: ok")])
                return model_id
            except Exception as exc:  # noqa: BLE001
                logger.info("Probe: %s unavailable (%s)", model_id, _status_label(exc))
        return None

    def warm_up(self) -> str | None:
        """Pick the serving model now (at app startup) rather than on the first
        question, so no user waits for the probes. Never raises."""
        if self._injected is not None or not self.api_key:
            return None
        try:
            self._load_candidates()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hosted LLM warm-up failed: %s", type(exc).__name__)
            return None
        return self.model

    def _build_chat_model(self, model_id: str, timeout: float | None = None,
                          max_tokens: int | None = None):
        """A LangChain ``ChatOpenAI`` client for ``model_id``."""
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_id,
            base_url=self.base_url,
            api_key=self._require_key(),
            temperature=self.config.temperature,
            max_tokens=max_tokens or self.config.max_new_tokens,
            # Short per-attempt timeout and no SDK retries: a struggling model
            # should hand over to the next candidate quickly, not stall the UI.
            timeout=timeout or self.config.api_timeout_s,
            max_retries=0,
        )

    def _model(self, overrides: dict[str, Any]):
        """The current model's LangChain client, bound to this request's params."""
        if self._injected is not None:
            client = self._injected
        else:
            self._require_key()
            if self.model == "auto":
                self._load_candidates()
            elif self._needs_probe and (
                time.monotonic() - self._last_probe >= self.config.api_reprobe_cooldown_s
            ):
                self._reprobe()
            client = self._clients.get(self.model)
            if client is None:
                client = self._clients[self.model] = self._build_chat_model(self.model)
        return client.bind(
            temperature=float(overrides.get("temperature", self.config.temperature)),
            max_tokens=int(overrides.get("max_new_tokens", self.config.max_new_tokens)),
        )

    def _advance(self, exc: Exception) -> bool:
        """Switch to the next candidate model after a retryable failure.

        Returns False when there is nothing left to try. The working model is
        kept for later requests, so only the first request pays for fallbacks.
        """
        if self._injected is not None or not self.api_key:
            return False
        self._load_candidates()
        try:
            index = self._candidates.index(self.model)
        except ValueError:
            index = -1
        if index + 1 >= len(self._candidates):
            return False
        failed, self.model = self.model, self._candidates[index + 1]
        logger.warning("Hosted model '%s' unavailable (%s); trying '%s'.",
                       failed, _status_label(exc), self.model)
        return True

    def _invoke(self, messages: Sequence[Message], overrides: dict[str, Any]):
        """Invoke the current model, falling back to the next candidate when
        the provider says the model is missing, overloaded or out of quota."""
        attempts = max(1, int(self.config.api_max_model_attempts))
        for attempt in range(attempts):
            try:
                return self._model(overrides).invoke(to_langchain_messages(messages))
            except Exception as exc:  # noqa: BLE001
                last_attempt = attempt == attempts - 1
                if last_attempt or not _is_retryable(exc) or not self._advance(exc):
                    if _is_retryable(exc) and self._listed:
                        self._needs_probe = True   # re-check before a later request
                    raise
        raise LLMError("No hosted model attempt was made.")  # pragma: no cover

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


_RETRYABLE_STATUS = {404, 408, 429, 500, 502, 503, 504}
_RETRYABLE_TEXT = ("not found", "overloaded", "unavailable", "resource_exhausted",
                   "quota", "rate limit", "timed out", "timeout")


def _status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _status_label(exc: Exception) -> str:
    status = _status(exc)
    return f"HTTP {status}" if status else type(exc).__name__


def _is_retryable(exc: Exception) -> bool:
    """Missing model (404), rate/quota limit (429), overload or outage (5xx),
    or a timeout: worth trying another model. Auth errors (401/403) are not."""
    status = _status(exc)
    if status is not None:
        return status in _RETRYABLE_STATUS
    name = type(exc).__name__.lower()
    text = str(exc)[:300].lower()
    if "timeout" in name or "notfound" in name or "ratelimit" in name:
        return True
    return any(term in text for term in _RETRYABLE_TEXT)


def _redact(text: str, secret: str | None) -> str:
    """Strip the API key from provider error text before it is logged or shown."""
    text = text[:300]
    return text.replace(secret, "***") if secret else text
