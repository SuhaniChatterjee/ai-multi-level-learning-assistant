"""Loader interface and the intermediate representation all loaders produce.

Every loader converts its format into a flat list of :class:`Block` objects.
A block is a contiguous span of text that carries its own provenance (page
number, heading path, content type). The chunker then groups blocks into
retrievable chunks without ever losing that provenance — this is what makes
precise citations possible.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from backend.utils.types import DocumentMetadata


@dataclass
class Block:
    """One provenance-carrying span of extracted text."""

    text: str
    page: int | None = None
    # Heading breadcrumb from document root, e.g. ["Chapter 1", "Background"].
    heading_path: list[str] = field(default_factory=list)
    # "text" | "heading" | "table" | "image_caption" | "code" | "list"
    content_type: str = "text"
    # Heading depth when content_type == "heading" (1 = H1).
    level: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def heading(self) -> str | None:
        """Nearest (deepest) heading above this block."""
        return self.heading_path[-1] if self.heading_path else None

    @property
    def section(self) -> str | None:
        """Full heading breadcrumb as a single string."""
        return " > ".join(self.heading_path) if self.heading_path else None


@dataclass
class LoadResult:
    """What a loader returns: blocks plus document-level metadata."""

    blocks: list[Block]
    metadata: DocumentMetadata

    @property
    def full_text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks if b.text.strip())


@runtime_checkable
class Loader(Protocol):
    """Structural interface for all document loaders."""

    name: str
    extensions: tuple[str, ...]

    def can_handle(self, path: Path) -> bool:
        """Whether this loader supports the given file."""
        ...

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        """Parse the file into blocks and metadata."""
        ...


class LoaderError(RuntimeError):
    """Raised when a document cannot be parsed."""


def checksum(text: str) -> str:
    """SHA-256 of the extracted text, used to detect unchanged re-ingests."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def make_document_id(source: str, text_checksum: str) -> str:
    """Stable document id derived from source path and content.

    Re-ingesting the same file with unchanged content yields the same id, so
    incremental indexing can skip or replace it deterministically.
    """
    return hashlib.sha256(f"{source}\x1f{text_checksum}".encode()).hexdigest()[:16]
