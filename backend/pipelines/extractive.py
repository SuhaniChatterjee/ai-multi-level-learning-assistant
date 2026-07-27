"""Extractive answer synthesis — the safety net under generation.

Why this exists
---------------
A RAG system's value is in *retrieval*; generation only phrases the result. When
the available generator is too small to phrase it well — ``flan-t5-base``, the
only model guaranteed offline here, answers "Why combine BM25 with dense search?"
with the two words "Hybrid retrieval" — the correct engineering response is not
to ship a broken answer. It is to fall back to answering **extractively**:
select the sentences from the retrieved context that actually address the
question and present them with citations.

An extractive answer is less fluent than a good abstractive one, but it has two
properties that matter more in a tutoring tool:

* it is **always grounded** — every sentence is verbatim from a source, so it
  cannot hallucinate;
* it is **always citable** — each sentence keeps the document it came from.

When a capable model is available (Ollama running Llama 3, or any 7B+ local
model) the pipeline uses it and this module never fires. The
:func:`is_degenerate` gate decides.
"""

from __future__ import annotations

import re
from typing import Sequence

from backend.embeddings.embedder import Embedder
from backend.prompts.templates import REFUSAL, get_mode
from backend.utils.observability import get_logger
from backend.utils.text import split_sentences, tokenize, truncate
from backend.utils.types import ScoredChunk

logger = get_logger(__name__)

# Answers shorter than this are treated as non-answers.
_MIN_ANSWER_CHARS = 40
_MIN_ANSWER_WORDS = 8


def is_degenerate(answer: str, question: str) -> tuple[bool, str]:
    """Whether a generated answer is unusable. Returns ``(degenerate, reason)``.

    Catches the specific failure modes small models exhibit: emitting a couple
    of words, echoing the question, looping a token, or producing text with
    almost no alphabetic content.
    """
    text = (answer or "").strip()
    if not text:
        return True, "empty"
    if REFUSAL.lower() in text.lower():
        return False, "explicit refusal"          # a valid, correct answer

    if len(text) < _MIN_ANSWER_CHARS or len(text.split()) < _MIN_ANSWER_WORDS:
        return True, f"too short ({len(text.split())} words)"

    letters = sum(c.isalpha() or c.isspace() for c in text)
    if letters / len(text) < 0.72:
        return True, "mostly non-alphabetic"

    # Near-verbatim echo of the question.
    if text.lower().rstrip("?.") == question.lower().rstrip("?."):
        return True, "echoed the question"

    # Degenerate repetition: one token dominating the output.
    words = [w for w in tokenize(text, remove_stopwords=False)]
    if len(words) >= 12:
        most_common = max(set(words), key=words.count)
        if words.count(most_common) / len(words) > 0.34:
            return True, f"repetition loop on '{most_common}'"

    # Repeated n-gram loop ("the the the", "A B A B A B").
    if re.search(r"\b(\w+(?:\s+\w+){0,3})\b(?:\s+\1\b){3,}", text, re.IGNORECASE):
        return True, "repeated n-gram"

    return False, ""


def _strip_heading_prefix(text: str, heading: str | None) -> str:
    """Remove the section title the chunker prepends for standalone context.

    Chunks are stored as ``"<heading>\\n\\n<body>"`` so an isolated chunk says
    what it is about. When extracting sentences we drop that prefix, otherwise
    the first sentence reads "Hybrid Retrieval Hybrid retrieval combines ...".
    """
    if not heading:
        return text
    stripped = text.lstrip()
    if stripped.startswith(heading):
        return stripped[len(heading):].lstrip("\n .:-").strip() or text
    return text


class ExtractiveAnswerer:
    """Builds a cited answer by selecting sentences from the retrieved context."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder

    # ------------------------------------------------------------------ #
    def answer(self, question: str, chunks: Sequence[ScoredChunk],
               mode: str = "College", max_sentences: int = 6) -> str:
        """Compose an extractive answer with ``[n]`` citation markers."""
        if not chunks:
            return REFUSAL

        candidates = self._collect_sentences(chunks)
        if not candidates:
            return REFUSAL

        ranked = self._rank(question, candidates)
        # Require a minimum relevance so we do not pad with unrelated sentences.
        selected = [c for c in ranked if c["score"] > 0.15][:max_sentences]
        if not selected:
            selected = ranked[:2]
        if not selected:
            return REFUSAL

        # Restore document order so the answer reads coherently rather than in
        # descending relevance order.
        selected.sort(key=lambda c: (c["doc_index"], c["sentence_index"]))
        return self._render(selected, mode)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _collect_sentences(chunks: Sequence[ScoredChunk]) -> list[dict]:
        """Flatten chunks into individually citable sentences."""
        # Respect the reranker: when it has clearly separated the candidates,
        # do not harvest sentences from chunks it scored near zero. Without this
        # the answer pads itself with off-topic material from weak chunks.
        confidences = [max(c.confidence, 0.0) for c in chunks]
        top = max(confidences, default=0.0)
        floor = 0.15 * top if top >= 0.4 else 0.0

        out: list[dict] = []
        for doc_index, (scored, confidence) in enumerate(zip(chunks, confidences), start=1):
            if confidence < floor:
                continue
            text = _strip_heading_prefix(scored.chunk.context_text, scored.chunk.heading)
            for sentence_index, sentence in enumerate(split_sentences(text)):
                cleaned = sentence.strip()
                # Skip headings and fragments: they add no explanatory value.
                if len(cleaned) < 40 or len(cleaned.split()) < 6:
                    continue
                out.append({
                    "text": cleaned,
                    "doc_index": doc_index,
                    "sentence_index": sentence_index,
                    "chunk_score": confidence,
                    "score": 0.0,
                })
        return out

    def _rank(self, question: str, candidates: list[dict]) -> list[dict]:
        """Score each sentence for relevance to the question."""
        sentences = [c["text"] for c in candidates]
        scores = self._similarity(question, sentences)
        for candidate, score in zip(candidates, scores):
            # Blend sentence relevance with the parent chunk's retrieval score,
            # so a good sentence in a strongly-retrieved chunk ranks highest.
            candidate["score"] = 0.8 * score + 0.2 * min(max(candidate["chunk_score"], 0.0), 1.0)
        return sorted(candidates, key=lambda c: c["score"], reverse=True)

    def _similarity(self, question: str, sentences: list[str]) -> list[float]:
        """Cosine similarity per sentence, with lexical overlap as fallback."""
        if self.embedder is not None:
            try:
                import numpy as np

                query = np.asarray(self.embedder.embed_query(question), dtype=np.float32)
                matrix = np.asarray(self.embedder.embed_documents(sentences), dtype=np.float32)
                query /= max(float(np.linalg.norm(query)), 1e-8)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                return (matrix / np.clip(norms, 1e-8, None) @ query).tolist()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Extractive embedding scoring failed: %s", exc)

        terms = set(tokenize(question))
        if not terms:
            return [0.0] * len(sentences)
        return [len(terms & set(tokenize(s))) / len(terms) for s in sentences]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _render(selected: list[dict], mode: str) -> str:
        """Format selected sentences into the requested explanation style."""
        resolved = get_mode(mode)

        # Interview mode wants bullets; the rest read better as prose.
        if resolved.key == "Interview":
            lines = [
                f"- {c['text'].rstrip('.')} [{c['doc_index']}]" for c in selected
            ]
            return "\n".join(lines)

        if resolved.key in {"ELI5", "School"}:
            # Keep it short for the simpler modes.
            selected = selected[:3]

        parts: list[str] = []
        for candidate in selected:
            sentence = candidate["text"].rstrip()
            if not sentence.endswith((".", "!", "?")):
                sentence += "."
            parts.append(f"{sentence} [{candidate['doc_index']}]")
        body = " ".join(parts)

        if resolved.key == "Teacher":
            body += "\n\nCheck yourself: can you explain this in your own words?"
        return truncate(body, 2000)
