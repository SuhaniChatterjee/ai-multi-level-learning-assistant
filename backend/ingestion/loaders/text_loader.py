"""Plain-text and Markdown loaders.

The Markdown loader is header-aware: it tracks the ATX/setext heading hierarchy
so every block knows its section breadcrumb, and it keeps fenced code blocks
intact rather than splitting them.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.ingestion.base import Block, LoaderError, LoadResult, checksum
from backend.utils.text import clean_text
from backend.utils.types import DocumentMetadata

_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_SETEXT = re.compile(r"^(=+|-+)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s+")


def _is_table(body: str) -> bool:
    """Whether a paragraph is a Markdown pipe table.

    Requires at least two rows and a majority of pipe-delimited lines, so a
    single sentence containing a ``|`` is not misclassified.
    """
    lines = [ln for ln in body.split("\n") if ln.strip()]
    if len(lines) < 2:
        return False
    piped = sum(1 for ln in lines if ln.strip().startswith("|") and ln.count("|") >= 2)
    return piped >= max(2, len(lines) * 0.6)


def _read(path: Path) -> str:
    """Read a text file, tolerating non-UTF-8 encodings."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            raise LoaderError(f"Cannot read {path.name}: {exc}") from exc
    raise LoaderError(f"Cannot decode {path.name} with any known encoding.")


class TextLoader:
    """Loader for ``.txt`` files. Paragraph-delimited blocks."""

    name = "text"
    extensions = (".txt",)

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        text = clean_text(_read(path))
        blocks = [
            Block(text=para.strip(), content_type="text")
            for para in text.split("\n\n")
            if para.strip()
        ]
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="txt",
            num_chars=len(text),
            checksum=checksum(text),
            title=path.stem,
        )
        return LoadResult(blocks=blocks, metadata=meta)


class MarkdownLoader:
    """Header-aware Markdown loader.

    Maintains a heading stack so that a paragraph nested under
    ``# Guide`` / ``## Install`` receives the breadcrumb ``Guide > Install``.
    """

    name = "markdown"
    extensions = (".md", ".markdown")

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        raw = _read(path)
        blocks = self.parse(raw)
        text = "\n\n".join(b.text for b in blocks)
        title = next((b.text for b in blocks if b.content_type == "heading"), path.stem)
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="markdown",
            num_chars=len(raw),
            checksum=checksum(raw),
            title=title,
        )
        return LoadResult(blocks=blocks, metadata=meta)

    # ------------------------------------------------------------------ #
    @staticmethod
    def parse(raw: str) -> list[Block]:
        """Split Markdown into heading-aware blocks."""
        lines = raw.replace("\r\n", "\n").split("\n")
        blocks: list[Block] = []
        # heading_stack holds (level, title) pairs currently in scope.
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []
        in_fence = False
        fence_marker = ""

        def current_path() -> list[str]:
            return [title for _, title in heading_stack]

        def flush(content_type: str = "text") -> None:
            nonlocal buffer
            body = "\n".join(buffer).strip()
            if body:
                # Detect pipe tables so the chunker treats them as atomic.
                if content_type == "text" and _is_table(body):
                    content_type = "table"
                blocks.append(
                    Block(text=body, heading_path=current_path(), content_type=content_type)
                )
            buffer = []

        for idx, line in enumerate(lines):
            fence = _FENCE.match(line)
            if fence:
                if not in_fence:
                    flush()
                    in_fence, fence_marker = True, fence.group(1)
                    buffer.append(line)
                elif line.strip().startswith(fence_marker):
                    buffer.append(line)
                    flush("code")
                    in_fence = False
                else:
                    buffer.append(line)
                continue

            if in_fence:
                buffer.append(line)
                continue

            atx = _ATX.match(line)
            # Setext heading: the *previous* line is the title, this one is ===/---
            setext = (
                _SETEXT.match(line)
                and buffer
                and buffer[-1].strip()
                and not _LIST_ITEM.match(buffer[-1])
            )

            if atx or setext:
                if atx:
                    level, title = len(atx.group(1)), atx.group(2).strip()
                    flush()
                else:
                    title = buffer.pop().strip()
                    level = 1 if line.strip().startswith("=") else 2
                    flush()
                # Pop headings at the same or deeper level, then push this one.
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                blocks.append(
                    Block(
                        text=title,
                        heading_path=current_path(),
                        content_type="heading",
                        level=level,
                    )
                )
                continue

            if not line.strip():
                flush()
            else:
                buffer.append(line)

        flush("code" if in_fence else "text")
        return blocks
