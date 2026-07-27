"""PDF loader with per-page provenance and heuristic heading detection.

Uses PyMuPDF when installed (better layout fidelity and real font sizes) and
falls back to ``pypdf``, which is always available here. Because ``pypdf`` gives
no font information, headings are inferred from typographic conventions:
short standalone lines that are title-cased, all-caps, or numbered.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.ingestion.base import Block, LoaderError, LoadResult, checksum
from backend.utils.observability import get_logger
from backend.utils.text import clean_text
from backend.utils.types import DocumentMetadata

logger = get_logger(__name__)

# "1.", "1.2", "Chapter 3", "Section 4 —"
_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|(?:chapter|section|part|appendix)\s+\w+)\b",
                       re.IGNORECASE)
_SENTENCE_ENDING = re.compile(r"[.!?;:,]$")
_MAX_HEADING_WORDS = 12
_MAX_HEADING_CHARS = 90


def _looks_like_heading(line: str) -> tuple[bool, int]:
    """Heuristically decide whether a line is a heading, and at what level.

    Returns ``(is_heading, level)``. Tuned to be conservative: a false positive
    only mislabels a section breadcrumb, but flagging body text as a heading
    would fragment the document.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > _MAX_HEADING_CHARS:
        return False, 0
    words = stripped.split()
    if len(words) > _MAX_HEADING_WORDS:
        return False, 0
    # Body sentences end in punctuation; headings usually do not.
    if _SENTENCE_ENDING.search(stripped) and not _NUMBERED.match(stripped):
        return False, 0
    # Numbered headings: depth from the dot count ("1.2.3" -> level 3).
    if _NUMBERED.match(stripped):
        leading = stripped.split()[0].rstrip(".")
        level = leading.count(".") + 1 if leading.replace(".", "").isdigit() else 1
        return True, min(level, 4)
    letters = [c for c in stripped if c.isalpha()]
    if not letters:
        return False, 0
    # ALL CAPS -> top-level heading.
    if all(c.isupper() for c in letters) and len(words) >= 1:
        return True, 1
    # Title Case with no trailing punctuation -> subheading.
    capitalised = sum(1 for w in words if w[:1].isupper())
    if capitalised >= max(2, int(len(words) * 0.7)) and len(words) <= 8:
        return True, 2
    return False, 0


class PDFLoader:
    """Extracts text page by page, preserving page numbers for citations."""

    name = "pdf"
    extensions = (".pdf",)

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        pages, title, engine = self._extract_pages(path)
        blocks = self._blocks_from_pages(pages)
        text = "\n\n".join(p for p in pages if p.strip())
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="pdf",
            num_pages=len(pages),
            num_chars=len(text),
            checksum=checksum(text),
            title=title or path.stem,
            extra={"engine": engine},
        )
        return LoadResult(blocks=blocks, metadata=meta)

    # ------------------------------------------------------------------ #
    def _extract_pages(self, path: Path) -> tuple[list[str], str | None, str]:
        """Return per-page text, a document title, and the engine used."""
        try:
            import fitz  # PyMuPDF - optional, better quality

            with fitz.open(path) as doc:
                pages = [page.get_text("text") or "" for page in doc]
                title = (doc.metadata or {}).get("title") or None
            return pages, title, "pymupdf"
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001 - fall through to pypdf
            logger.debug("PyMuPDF failed on %s (%s); falling back to pypdf", path.name, exc)

        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise LoaderError("Neither PyMuPDF nor pypdf is installed.") from exc

        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                # Try the common empty-password case; otherwise refuse.
                try:
                    reader.decrypt("")
                except Exception as exc:  # noqa: BLE001
                    raise LoaderError(f"{path.name} is password-protected.") from exc
            pages = [(page.extract_text() or "") for page in reader.pages]
            title = None
            if reader.metadata:
                title = reader.metadata.get("/Title") or None
            return pages, (str(title) if title else None), "pypdf"
        except LoaderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LoaderError(f"Failed to parse PDF {path.name}: {exc}") from exc

    @staticmethod
    def _blocks_from_pages(pages: list[str]) -> list[Block]:
        """Convert raw page text into heading-aware blocks."""
        blocks: list[Block] = []
        heading_stack: list[tuple[int, str]] = []
        for page_no, raw in enumerate(pages, start=1):
            page_text = clean_text(raw)
            if not page_text.strip():
                continue
            buffer: list[str] = []

            def flush(page_no: int = page_no) -> None:
                nonlocal buffer
                body = "\n".join(buffer).strip()
                if body:
                    blocks.append(
                        Block(
                            text=body,
                            page=page_no,
                            heading_path=[t for _, t in heading_stack],
                            content_type="text",
                        )
                    )
                buffer = []

            for line in page_text.split("\n"):
                is_heading, level = _looks_like_heading(line)
                if is_heading:
                    flush()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, line.strip()))
                    blocks.append(
                        Block(
                            text=line.strip(),
                            page=page_no,
                            heading_path=[t for _, t in heading_stack],
                            content_type="heading",
                            level=level,
                        )
                    )
                elif not line.strip():
                    flush()
                else:
                    buffer.append(line)
            flush()
        return blocks
