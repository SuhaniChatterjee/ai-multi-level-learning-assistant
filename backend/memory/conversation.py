"""Conversation memory.

Two strategies behind one interface:

* **Window memory** — keep the last N turns verbatim. Cheap and lossless for
  recent context, which is what follow-up questions actually depend on.
* **Summary-buffer memory** — additionally roll older turns into a running
  summary, so long conversations keep their thread without growing the prompt
  without bound.

Summarisation is extractive by default (first sentence of each turn), because
an abstractive summary from a small local model is often worse than no summary.
When a capable LLM is supplied it is used instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.config.settings import MemoryConfig
from backend.llm.base import LLMProvider, Message
from backend.utils.observability import get_logger
from backend.utils.text import split_sentences, truncate

logger = get_logger(__name__)


@dataclass
class Turn:
    """One message in a conversation."""

    role: str          # "user" | "assistant"
    content: str
    citations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content, "citations": self.citations}


class ConversationMemory:
    """Windowed conversation history with optional rolling summarisation."""

    def __init__(self, config: MemoryConfig | None = None,
                 llm: LLMProvider | None = None) -> None:
        self.config = config or MemoryConfig()
        self.llm = llm
        self._turns: list[Turn] = []
        self._summary: str = ""

    # ------------------------------------------------------------------ #
    def add_user(self, content: str) -> None:
        self._turns.append(Turn(role="user", content=content))
        self._maybe_summarize()

    def add_assistant(self, content: str,
                      citations: list[dict[str, Any]] | None = None) -> None:
        self._turns.append(Turn(role="assistant", content=content,
                                citations=citations or []))
        self._maybe_summarize()

    def clear(self) -> None:
        self._turns.clear()
        self._summary = ""

    # ------------------------------------------------------------------ #
    @property
    def summary(self) -> str:
        return self._summary

    def turns(self) -> list[Turn]:
        return list(self._turns)

    def history(self, include_summary: bool = True) -> list[dict[str, str]]:
        """Recent turns as chat dicts, optionally prefixed with the summary."""
        if not self.config.enabled:
            return []
        window = self.config.window_turns * 2  # a "turn" is user + assistant
        recent = self._turns[-window:] if window > 0 else []
        messages: list[dict[str, str]] = []
        if include_summary and self._summary:
            messages.append(
                {"role": "user",
                 "content": f"[Summary of earlier conversation: {self._summary}]"}
            )
        messages.extend({"role": t.role, "content": t.content} for t in recent)
        return messages

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self._summary, "turns": [t.to_dict() for t in self._turns]}

    @classmethod
    def from_dict(cls, data: dict[str, Any], config: MemoryConfig | None = None,
                  llm: LLMProvider | None = None) -> "ConversationMemory":
        """Restore memory from a serialised session (used by the API and UI)."""
        memory = cls(config, llm)
        memory._summary = data.get("summary", "")
        for turn in data.get("turns", []):
            role = turn.get("role")
            if role in {"user", "assistant"}:
                memory._turns.append(
                    Turn(role=role, content=turn.get("content", ""),
                         citations=turn.get("citations", []))
                )
        return memory

    # ------------------------------------------------------------------ #
    def _maybe_summarize(self) -> None:
        """Fold turns that have fallen out of the window into the summary."""
        if not (self.config.enabled and self.config.summarize_older):
            return
        window = self.config.window_turns * 2
        if len(self._turns) <= window:
            return

        overflow = self._turns[: len(self._turns) - window]
        if not overflow:
            return
        self._summary = truncate(
            self._summarize(overflow, self._summary), self.config.max_summary_chars
        )
        # Retain only the window; older content now lives in the summary.
        self._turns = self._turns[len(self._turns) - window:]
        logger.debug("Summarised %d older turns (summary=%d chars)",
                     len(overflow), len(self._summary))

    def _summarize(self, turns: list[Turn], existing: str) -> str:
        """Produce an updated running summary."""
        transcript = "\n".join(
            f"{t.role.capitalize()}: {truncate(t.content, 400)}" for t in turns
        )
        if self.llm is not None:
            try:
                prompt = (
                    "Update the running summary of this tutoring conversation. "
                    "Keep it under 100 words, factual, and focused on what the "
                    "learner asked about.\n\n"
                    f"Existing summary: {existing or '(none)'}\n\n"
                    f"New exchanges:\n{transcript}\n\nUpdated summary:"
                )
                result = self.llm.generate(
                    [Message(role="user", content=prompt)],
                    max_new_tokens=160, temperature=0.0,
                )
                text = result.text.strip()
                if not result.error and 20 < len(text) < 1500:
                    return text
            except Exception as exc:  # noqa: BLE001
                logger.debug("LLM summarisation failed: %s", exc)

        # Extractive fallback: first sentence of each user turn.
        topics: list[str] = []
        for turn in turns:
            if turn.role != "user":
                continue
            sentences = split_sentences(turn.content)
            if sentences:
                topics.append(sentences[0])
        joined = " ".join(topics)
        return f"{existing} {joined}".strip() if existing else joined
