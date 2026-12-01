"""Hosted chat-completions provider (OpenAI-compatible API).

Why this exists
---------------
A free 1 GB container cannot hold a local LLM, so the deployed demo used to run
in extractive mode: answers were stitched together from source sentences. That
is grounded, but it cannot *adapt* an explanation, which is the whole point of
the difficulty levels (ELI5 ... Interview). A hosted model fixes that while the
container stays small: generation happens behind an HTTPS call.

Any OpenAI-compatible ``/chat/completions`` endpoint works. The default is
Google Gemini's OpenAI-compatible endpoint, whose free tier needs only an API
key. Groq, OpenRouter, Together, a vLLM server or OpenAI itself work by
changing ``api_base_url`` / ``api_model``.

The key is read from the environment (``GEMINI_API_KEY`` or ``LLM_API_KEY``;
on Streamlit Cloud, top-level secrets are mirrored into the environment) and is
never logged. Retrieval, citations and the groundedness gate are unchanged: if
the hosted model fails or produces an unsupported answer, the pipeline still
falls back to an extractive, cited answer.
"""

from __future__ import annotations

import json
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


class HostedChatProvider:
    """Chat completions over an OpenAI-compatible HTTP API."""

    name = "hosted"

    def __init__(self, config: LLMConfig | None = None, api_key: str | None = None) -> None:
        self.config = config or LLMConfig()
        self.base_url = self.config.api_base_url.rstrip("/")
        self.model = self.config.api_model
        self._api_key = api_key

    @property
    def api_key(self) -> str | None:
        return self._api_key or hosted_api_key()

    def is_available(self) -> bool:
        """Configured with a key. Not probed over the network: a request that
        fails later returns an error result and the pipeline falls back."""
        return bool(self.api_key)

    # ------------------------------------------------------------------ #
    def _headers(self) -> dict[str, str]:
        key = self.api_key
        if not key:
            raise LLMError(
                "No hosted LLM API key configured. Set GEMINI_API_KEY (or LLM_API_KEY)."
            )
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def _payload(self, messages: Sequence[Message], stream: bool,
                 overrides: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": float(overrides.get("temperature", self.config.temperature)),
            "top_p": float(overrides.get("top_p", self.config.top_p)),
            "max_tokens": int(overrides.get("max_new_tokens", self.config.max_new_tokens)),
            "stream": stream,
        }

    @staticmethod
    def _error_detail(response) -> str:
        """Provider error message without echoing request headers (the key)."""
        try:
            body = response.json()
            err = body[0] if isinstance(body, list) and body else body
            message = (err.get("error") or {}).get("message") if isinstance(err, dict) else None
            return f"HTTP {response.status_code}: {message or response.text[:200]}"
        except Exception:  # noqa: BLE001
            return f"HTTP {response.status_code}: {response.text[:200]}"

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        start = time.perf_counter()
        try:
            import requests

            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=self._payload(messages, False, overrides),
                timeout=self.config.request_timeout_s,
            )
            if response.status_code >= 400:
                raise LLMError(self._error_detail(response))
            data = response.json()
            choice = (data.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content") or "").strip()
            usage = data.get("usage") or {}
            return GenerationResult(
                text=text,
                provider=self.name,
                model=self.model,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                truncated=choice.get("finish_reason") == "length",
            )
        except Exception as exc:  # noqa: BLE001 - never fail the request
            logger.error("Hosted LLM generation failed: %s", exc)
            return GenerationResult(
                text="", provider=self.name, model=self.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=f"{type(exc).__name__}: {exc}",
            )

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        """Server-sent events: ``data: {json}`` lines, terminated by ``[DONE]``."""
        try:
            import requests

            with requests.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=self._payload(messages, True, overrides),
                timeout=self.config.request_timeout_s,
                stream=True,
            ) as response:
                if response.status_code >= 400:
                    raise LLMError(self._error_detail(response))
                for raw in response.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    data = raw[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for choice in event.get("choices") or []:
                        token = (choice.get("delta") or {}).get("content")
                        if token:
                            yield token
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Hosted LLM streaming failed: %s", exc)
            raise LLMError(str(exc)) from exc
