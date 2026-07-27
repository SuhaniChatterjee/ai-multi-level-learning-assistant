"""Query transformations.

The user's literal question is often a poor retrieval key: follow-ups depend on
prior turns ("why does that happen?"), phrasing may not match the corpus
vocabulary, and a single embedding covers only one region of vector space.

Five transformations address this:

* **Rewriting** — resolve a follow-up into a standalone question using history.
* **Expansion** — append related lexical terms to help BM25.
* **Multi-query** — generate paraphrases and fuse their results.
* **HyDE** — embed a *hypothetical answer* rather than the question, because
  answers live nearer to passages than questions do in embedding space.
* **Self-query** — extract metadata filters ("in chapter 3 of the PDF") from
  natural language.

Every transformation degrades to the identity function. Small local models
produce unreliable rewrites, so each output is validated and rejected if it
looks degenerate — a bad rewrite is strictly worse than no rewrite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from backend.config.settings import QueryTransformConfig
from backend.llm.base import LLMProvider, Message
from backend.utils.observability import get_logger
from backend.utils.text import STOPWORDS, tokenize

logger = get_logger(__name__)


@dataclass
class TransformedQuery:
    """Result of the query-understanding stage."""

    original: str
    rewritten: str
    queries: list[str] = field(default_factory=list)   # all variants to search
    filters: dict[str, Any] = field(default_factory=dict)
    hyde_document: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def primary(self) -> str:
        return self.rewritten or self.original


# Conservative synonym map for lexical expansion. A static table is predictable
# and free; an LLM call here would double latency for marginal gain.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ml": ("machine learning",),
    "ai": ("artificial intelligence",),
    "nn": ("neural network",),
    "cnn": ("convolutional neural network",),
    "rnn": ("recurrent neural network",),
    "llm": ("large language model",),
    "nlp": ("natural language processing",),
    "db": ("database",),
    "api": ("interface", "endpoint"),
    "os": ("operating system",),
    "backprop": ("backpropagation",),
    "sgd": ("stochastic gradient descent",),
    "lr": ("learning rate",),
    "rag": ("retrieval augmented generation",),
    "gpu": ("graphics processing unit",),
    "cpu": ("processor",),
    "diff": ("difference", "compare"),
    "pros": ("advantages", "benefits"),
    "cons": ("disadvantages", "drawbacks"),
    "define": ("definition", "meaning"),
    "explain": ("description", "how it works"),
}

# Queries that need no retrieval at all (adaptive retrieval).
_CHITCHAT = re.compile(
    r"^\s*(hi|hey|hello|thanks?|thank you|ok(ay)?|got it|cool|nice|bye|goodbye|"
    r"good (morning|evening|afternoon)|how are you)[\s!.?]*$",
    re.IGNORECASE,
)

# Self-query patterns: natural language -> metadata filter.
_FILTER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bon page (\d+)\b", re.IGNORECASE), "page"),
    (re.compile(r"\bpage (\d+)\b", re.IGNORECASE), "page"),
    (re.compile(r"\bin ([\w\-. ]+\.(?:pdf|docx|pptx|md|txt|csv|html))\b", re.IGNORECASE),
     "filename"),
)


class QueryTransformer:
    """Applies the configured query transformations."""

    def __init__(self, config: QueryTransformConfig | None = None,
                 llm: LLMProvider | None = None) -> None:
        self.config = config or QueryTransformConfig()
        self.llm = llm

    # ------------------------------------------------------------------ #
    def transform(self, question: str,
                  history: Sequence[dict[str, str]] | None = None) -> TransformedQuery:
        """Run the full transformation chain."""
        question = question.strip()[: self.config.max_query_chars]
        result = TransformedQuery(original=question, rewritten=question)

        if self.config.self_query_enabled:
            cleaned, filters = self.extract_filters(question)
            if filters:
                result.filters = filters
                result.rewritten = cleaned or question
                result.notes.append(f"filters={filters}")

        if self.config.rewrite_enabled and history:
            rewritten = self.rewrite(result.rewritten, history)
            if rewritten != result.rewritten:
                result.rewritten = rewritten
                result.notes.append("rewritten from history")

        variants = [result.rewritten]

        if self.config.expansion_enabled:
            expanded = self.expand(result.rewritten)
            if expanded and expanded != result.rewritten:
                variants.append(expanded)
                result.notes.append("lexically expanded")

        if self.config.multi_query_enabled:
            for variant in self.multi_query(result.rewritten, self.config.multi_query_count):
                if variant not in variants:
                    variants.append(variant)
            if len(variants) > 2:
                result.notes.append(f"{len(variants)} query variants")

        if self.config.hyde_enabled:
            hypothetical = self.hyde(result.rewritten)
            if hypothetical:
                result.hyde_document = hypothetical
                variants.append(hypothetical)
                result.notes.append("HyDE")

        result.queries = variants
        return result

    # ------------------------------------------------------------------ #
    @staticmethod
    def is_chitchat(question: str) -> bool:
        """Whether the query is conversational and needs no retrieval."""
        return bool(_CHITCHAT.match(question.strip()))

    @staticmethod
    def extract_filters(question: str) -> tuple[str, dict[str, Any]]:
        """Pull metadata constraints out of the question (self-query retrieval).

        Returns the question with the filter phrases removed, plus the filters.
        """
        filters: dict[str, Any] = {}
        cleaned = question
        for pattern, field_name in _FILTER_PATTERNS:
            match = pattern.search(cleaned)
            if not match:
                continue
            value: Any = match.group(1)
            if field_name == "page":
                try:
                    value = int(value)
                except ValueError:
                    continue
            filters[field_name] = value
            cleaned = pattern.sub(" ", cleaned, count=1)
        return re.sub(r"\s{2,}", " ", cleaned).strip(), filters

    @staticmethod
    def expand(question: str) -> str:
        """Append known expansions of acronyms and shorthand for BM25's benefit."""
        tokens = tokenize(question, remove_stopwords=False)
        additions: list[str] = []
        for token in tokens:
            for synonym in _SYNONYMS.get(token, ()):
                if synonym not in question.lower() and synonym not in additions:
                    additions.append(synonym)
        return f"{question} {' '.join(additions)}".strip() if additions else question

    # ------------------------------------------------------------------ #
    def rewrite(self, question: str, history: Sequence[dict[str, str]]) -> str:
        """Turn a context-dependent follow-up into a standalone question."""
        if not history or self.llm is None:
            return question
        # Cheap heuristic gate: only questions with dangling references need this.
        if not re.search(r"\b(it|that|this|they|them|those|these|he|she|its|their)\b",
                         question, re.IGNORECASE) and len(question.split()) > 4:
            return question

        transcript = "\n".join(
            f"{turn.get('role', 'user').capitalize()}: {turn.get('content', '')[:400]}"
            for turn in list(history)[-4:]
        )
        prompt = (
            "Rewrite the follow-up question as a standalone question that can be "
            "understood without the conversation. Reply with the rewritten question only.\n\n"
            f"Conversation:\n{transcript}\n\nFollow-up: {question}\n\nStandalone question:"
        )
        candidate = self._ask(prompt, max_new_tokens=64)
        return self._validate_rewrite(candidate, question)

    @staticmethod
    def _validate_rewrite(candidate: str, fallback: str) -> str:
        """Reject degenerate rewrites from weak models."""
        if not candidate:
            return fallback
        candidate = candidate.strip().strip('"').split("\n")[0].strip()
        if not candidate or len(candidate) < 8:
            return fallback
        # A rewrite far longer than the original usually means the model answered
        # the question instead of rewriting it.
        if len(candidate) > max(200, len(fallback) * 4):
            return fallback
        if candidate.lower().startswith(("i ", "sorry", "as an ai", "here is", "answer:")):
            return fallback
        return candidate

    def multi_query(self, question: str, count: int = 3) -> list[str]:
        """Generate paraphrases of the question.

        Falls back to deterministic template variants when no LLM is available
        or the model's output is unusable — still useful, since BM25 and the
        embedder react differently to different surface forms.
        """
        variants = self._template_variants(question)
        if self.llm is None:
            return variants[: max(0, count - 1)]

        prompt = (
            f"Generate {count} different search queries that would find documents "
            f"answering this question. One per line, no numbering, no explanation.\n\n"
            f"Question: {question}\n\nQueries:"
        )
        raw = self._ask(prompt, max_new_tokens=128)
        generated: list[str] = []
        for line in raw.split("\n"):
            cleaned = re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line).strip().strip('"')
            # Reject echoes of the original and degenerate one-word output.
            if (8 < len(cleaned) < 200 and cleaned.lower() != question.lower()
                    and len(cleaned.split()) >= 2):
                generated.append(cleaned)
        if generated:
            return generated[:count]
        return variants[: max(0, count - 1)]

    @staticmethod
    def _template_variants(question: str) -> list[str]:
        """LLM-free paraphrases built from the question's content words."""
        terms = [t for t in tokenize(question) if t not in STOPWORDS]
        if not terms:
            return []
        keywords = " ".join(terms[:6])
        return [keywords, f"definition and explanation of {keywords}"]

    def hyde(self, question: str) -> str:
        """Hypothetical Document Embeddings.

        Generates a plausible answer and uses *that* as the retrieval key. The
        text may be factually wrong — it only has to look like the passage we
        want, since passage-to-passage similarity beats question-to-passage.
        """
        if self.llm is None:
            return ""
        prompt = (
            "Write a short factual paragraph that would answer this question, "
            "as it might appear in a textbook. Two or three sentences.\n\n"
            f"Question: {question}\n\nPassage:"
        )
        passage = self._ask(prompt, max_new_tokens=160)
        return passage if len(passage) > 40 else ""

    # ------------------------------------------------------------------ #
    def _ask(self, prompt: str, max_new_tokens: int = 128) -> str:
        """Single-shot LLM call that never raises."""
        if self.llm is None:
            return ""
        try:
            result = self.llm.generate(
                [Message(role="user", content=prompt)],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )
            if result.error:
                logger.debug("Query transform LLM call failed: %s", result.error)
                return ""
            return result.text.strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Query transform failed: %s", exc)
            return ""
