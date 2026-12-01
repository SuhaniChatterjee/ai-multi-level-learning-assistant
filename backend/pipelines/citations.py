"""Citation extraction and groundedness checking.

The prompt instructs the model to cite ``[n]``. This module parses those markers
back into structured :class:`~backend.utils.types.Citation` objects and — because
small models cite unreliably — verifies the answer against the context rather
than trusting the markers.

Groundedness is measured by lexical overlap between the answer's content words
and the supplied context. It is a heuristic, not a proof, but it reliably catches
the failure that matters: an answer composed largely of terms that appear nowhere
in the retrieved documents.
"""

from __future__ import annotations

import re
from typing import Sequence

from backend.prompts.templates import REFUSAL
from backend.utils.observability import get_logger
from backend.utils.text import STOPWORDS, tokenize, truncate
from backend.utils.types import Citation, ScoredChunk

logger = get_logger(__name__)

# Matches [1], [2,3], [1, 2] and [1][2].
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_markers(answer: str) -> list[int]:
    """Return the 1-based document numbers cited in the answer, in order."""
    found: list[int] = []
    for match in _MARKER.finditer(answer):
        for part in match.group(1).split(","):
            try:
                number = int(part.strip())
            except ValueError:
                continue
            if number not in found:
                found.append(number)
    return found


def build_citations(answer: str, chunks: Sequence[ScoredChunk],
                    include_uncited: bool = False) -> list[Citation]:
    """Map ``[n]`` markers onto the chunks that produced them.

    ``include_uncited`` adds the remaining retrieved chunks as sources, which is
    what the UI shows when the model failed to emit markers at all.
    """
    cited = extract_markers(answer)
    citations: list[Citation] = []
    used: set[int] = set()

    for number in cited:
        index = number - 1
        if not (0 <= index < len(chunks)):
            # The model invented a document number; drop it rather than
            # attaching a claim to the wrong source.
            logger.debug("Dropping out-of-range citation [%d]", number)
            continue
        used.add(index)
        citations.append(_to_citation(number, chunks[index]))

    if include_uncited:
        for index, scored in enumerate(chunks):
            if index not in used:
                citations.append(_to_citation(index + 1, scored))

    return citations


def _to_citation(number: int, scored: ScoredChunk) -> Citation:
    chunk = scored.chunk
    return Citation(
        marker=f"[{number}]",
        document=chunk.filename or chunk.source or chunk.document_id,
        page=chunk.page,
        section=chunk.section,
        chunk_id=chunk.chunk_id,
        confidence=scored.confidence,
        snippet=truncate(chunk.text.strip().replace("\n", " "), 240),
    )


def groundedness(answer: str, chunks: Sequence[ScoredChunk]) -> float:
    """Fraction of the answer's content words that appear in the context.

    Returns 1.0 for an explicit refusal (correctly declining is fully grounded)
    and 0.0 when there is no context at all.
    """
    if not answer.strip():
        return 0.0
    if REFUSAL.lower() in answer.lower():
        return 1.0
    if not chunks:
        return 0.0

    answer_terms = {t for t in tokenize(answer) if t not in STOPWORDS and len(t) > 2}
    if not answer_terms:
        return 1.0  # nothing substantive was asserted

    context_terms: set[str] = set()
    for scored in chunks:
        context_terms.update(tokenize(scored.chunk.context_text))

    overlap = answer_terms & context_terms
    return round(len(overlap) / len(answer_terms), 4)


def is_grounded(answer: str, chunks: Sequence[ScoredChunk], threshold: float = 0.55) -> bool:
    """Whether the answer is sufficiently supported by the retrieved context."""
    return groundedness(answer, chunks) >= threshold


def renumber_answer(answer: str, chunks: Sequence[ScoredChunk]) -> str:
    """Strip citation markers that point at documents which were not retrieved.

    Prevents an answer from displaying ``[7]`` when only five documents exist.
    """
    limit = len(chunks)

    def replace(match: re.Match[str]) -> str:
        numbers = [n.strip() for n in match.group(1).split(",")]
        valid = [n for n in numbers if n.isdigit() and 1 <= int(n) <= limit]
        return f"[{', '.join(valid)}]" if valid else ""

    # Tidy spaces left where an invalid marker was removed, but keep line
    # breaks: collapsing all whitespace used to merge the model's paragraphs,
    # headings and list items into one run-on block.
    text = re.sub(r"[ \t]{2,}", " ", _MARKER.sub(replace, answer))
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
