"""Vector store interface and metadata filtering.

Every backend (NumPy, FAISS, Chroma) implements :class:`VectorStore`, so the
retriever is written once and the index technology becomes a config value.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from backend.utils.types import Chunk


@runtime_checkable
class VectorStore(Protocol):
    """Persistent similarity index over chunks."""

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        """Insert or replace chunks. Returns the number written."""
        ...

    def search(self, vector: Sequence[float], k: int,
               filters: dict[str, Any] | None = None) -> list[tuple[Chunk, float]]:
        """Return the ``k`` nearest chunks with similarity scores."""
        ...

    def delete_document(self, document_id: str) -> int:
        """Remove every chunk belonging to a document. Returns the count."""
        ...

    def get_all(self) -> list[Chunk]:
        """Every chunk in the store (used to build the BM25 index)."""
        ...

    def count(self) -> int:
        """Number of indexed chunks."""
        ...

    def documents(self) -> list[dict[str, Any]]:
        """Document-level summary of what is indexed."""
        ...

    def persist(self) -> None:
        """Flush to disk."""
        ...

    def clear(self) -> None:
        """Drop everything."""
        ...


def matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    """Evaluate a metadata filter against a chunk.

    Supported forms::

        {"filename": "a.pdf"}                  # equality
        {"filename": ["a.pdf", "b.pdf"]}       # membership
        {"page": {"gte": 3, "lte": 10}}        # range
        {"section": {"contains": "Methods"}}   # case-insensitive substring
    """
    if not filters:
        return True

    for key, condition in filters.items():
        value = getattr(chunk, key, None)
        if value is None and isinstance(chunk.extra, dict):
            value = chunk.extra.get(key)

        if isinstance(condition, dict):
            for op, operand in condition.items():
                if not _compare(value, op, operand):
                    return False
        elif isinstance(condition, (list, tuple, set)):
            if value not in condition:
                return False
        else:
            if value != condition:
                return False
    return True


def _compare(value: Any, op: str, operand: Any) -> bool:
    """Apply one filter operator, treating type errors as non-matches."""
    try:
        if op == "eq":
            return value == operand
        if op == "ne":
            return value != operand
        if op == "in":
            return value in operand
        if op == "nin":
            return value not in operand
        if op == "contains":
            return operand.lower() in str(value or "").lower()
        if value is None:
            return False
        if op == "gt":
            return value > operand
        if op == "gte":
            return value >= operand
        if op == "lt":
            return value < operand
        if op == "lte":
            return value <= operand
    except TypeError:
        return False
    return False
