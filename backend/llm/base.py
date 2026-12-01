"""LLM provider interface.

Every provider — local transformers, Ollama, HuggingFace Inference — implements
:class:`LLMProvider`, so switching models is a config change and nothing in the
pipeline knows which backend is in use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Protocol, Sequence, runtime_checkable


@dataclass
class Message:
    """One chat turn."""

    role: Literal["system", "user", "assistant"]
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class GenerationResult:
    """A completion plus the metadata needed for observability."""

    text: str
    provider: str = ""
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = 0.0
    truncated: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """Structural interface for text generation backends."""

    name: str
    model: str

    def generate(self, messages: Sequence[Message], **overrides: Any) -> GenerationResult:
        """Produce a single completion."""
        ...

    def stream(self, messages: Sequence[Message], **overrides: Any) -> Iterator[str]:
        """Yield the completion incrementally."""
        ...

    def is_available(self) -> bool:
        """Whether this backend can serve a request right now."""
        ...


class LLMError(RuntimeError):
    """Raised when generation fails irrecoverably."""


def messages_to_prompt(messages: Sequence[Message]) -> str:
    """Flatten a chat transcript for models without a chat template.

    Encoder-decoder models such as FLAN-T5 have no chat format, so roles are
    rendered as plain labelled sections.
    """
    parts: list[str] = []
    for message in messages:
        if message.role == "system":
            parts.append(message.content)
        elif message.role == "user":
            parts.append(f"Question: {message.content}")
        else:
            parts.append(f"Answer: {message.content}")
    return "\n\n".join(parts).strip()
