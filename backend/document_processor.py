"""Backwards-compatibility shim for the original document-processing module.

The original exposed two functions, both preserved here:

* :func:`extract_text_from_pdf` — now routed through the richer PDF loader,
  which additionally tracks page numbers and headings.
* :func:`chunk_text` — now routed through the context-aware :class:`Chunker`
  instead of a fixed-size splitter, so chunk boundaries land on sentence and
  section boundaries.

New code should use :mod:`backend.ingestion` directly, which returns
:class:`~backend.utils.types.Chunk` objects carrying citation metadata rather
than bare strings.
"""

from __future__ import annotations

import os
from pathlib import Path

from backend.config.settings import ChunkingConfig
from backend.ingestion.base import Block
from backend.ingestion.chunking import Chunker
from backend.ingestion.loaders.pdf_loader import PDFLoader
from backend.utils.types import DocumentMetadata

__all__ = ["chunk_text", "extract_text_from_pdf"]


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF as a single string.

    Preserved for compatibility. Raises ``FileNotFoundError`` exactly as before.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")
    result = PDFLoader().load(Path(pdf_path), document_id="legacy", source=pdf_path)
    return result.full_text


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks.

    Same signature as the original, but backed by the context-aware chunker:
    boundaries respect sentences and paragraphs rather than falling on a fixed
    character offset.
    """
    if not text or not text.strip():
        return []
    chunker = Chunker(ChunkingConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy="sentence",
        parent_child_enabled=False,
    ))
    blocks = [Block(text=para.strip()) for para in text.split("\n\n") if para.strip()]
    metadata = DocumentMetadata(
        document_id="legacy", filename="text", source="inline",
        content_type="txt", num_chars=len(text),
    )
    return [c.text for c in chunker.chunk(blocks, metadata)]
