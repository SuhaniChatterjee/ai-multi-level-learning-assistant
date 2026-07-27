"""DOCX and PPTX loaders implemented with the standard library only.

``python-docx`` / ``python-pptx`` are not available in this environment and the
project must run without new installs. Both formats are OOXML: a ZIP container
of XML parts. Parsing them directly with ``zipfile`` + ``ElementTree`` is
straightforward and removes two dependencies.

Security: OOXML files are ZIPs, so both loaders enforce an uncompressed-size
budget to defeat zip bombs before any XML is parsed.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from backend.ingestion.base import Block, LoaderError, LoadResult, checksum
from backend.utils.observability import get_logger
from backend.utils.text import clean_text
from backend.utils.types import DocumentMetadata

logger = get_logger(__name__)

# OOXML namespaces
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dc": "http://purl.org/dc/elements/1.1/",
}

# Refuse archives whose declared uncompressed size exceeds this.
_MAX_UNCOMPRESSED_BYTES = 400 * 1024 * 1024
_HEADING_STYLE = re.compile(r"^heading\s*(\d+)$", re.IGNORECASE)
_SLIDE_NUM = re.compile(r"slide(\d+)\.xml$")


def _open_ooxml(path: Path) -> zipfile.ZipFile:
    """Open an OOXML container, rejecting zip bombs."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise LoaderError(f"{path.name} is not a valid Office file: {exc}") from exc
    total = sum(info.file_size for info in zf.infolist())
    if total > _MAX_UNCOMPRESSED_BYTES:
        zf.close()
        raise LoaderError(
            f"{path.name} expands to {total / 1e6:.0f} MB, which exceeds the safety limit."
        )
    return zf


def _core_properties(zf: zipfile.ZipFile) -> dict[str, str]:
    """Read docProps/core.xml for title/author when present."""
    try:
        root = ET.fromstring(zf.read("docProps/core.xml"))
    except (KeyError, ET.ParseError):
        return {}
    out: dict[str, str] = {}
    for tag, key in (("dc:title", "title"), ("dc:creator", "author"),
                     ("dc:subject", "subject")):
        el = root.find(tag, NS)
        if el is not None and el.text:
            out[key] = el.text.strip()
    return out


def _para_text(paragraph: ET.Element) -> str:
    """Concatenate all text runs in a ``w:p``, honouring tabs and breaks."""
    parts: list[str] = []
    for node in paragraph.iter():
        tag = node.tag.split("}")[-1]
        if tag == "t" and node.text:
            parts.append(node.text)
        elif tag == "tab":
            parts.append("\t")
        elif tag in {"br", "cr"}:
            parts.append("\n")
    return "".join(parts).strip()


class DocxLoader:
    """Word document loader. Maps Word heading styles to a heading hierarchy."""

    name = "docx"
    extensions = (".docx",)

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        with _open_ooxml(path) as zf:
            props = _core_properties(zf)
            try:
                root = ET.fromstring(zf.read("word/document.xml"))
            except KeyError as exc:
                raise LoaderError(f"{path.name} has no word/document.xml part.") from exc
            except ET.ParseError as exc:
                raise LoaderError(f"Malformed DOCX XML in {path.name}: {exc}") from exc

        blocks = self._parse_body(root)
        text = "\n\n".join(b.text for b in blocks)
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="docx",
            num_chars=len(text),
            checksum=checksum(text),
            title=props.get("title") or path.stem,
            extra={k: v for k, v in props.items() if k != "title"},
        )
        return LoadResult(blocks=blocks, metadata=meta)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_body(root: ET.Element) -> list[Block]:
        body = root.find("w:body", NS)
        if body is None:
            return []
        blocks: list[Block] = []
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []

        def path_now() -> list[str]:
            return [t for _, t in heading_stack]

        def flush() -> None:
            nonlocal buffer
            body_text = "\n".join(buffer).strip()
            if body_text:
                blocks.append(
                    Block(text=body_text, heading_path=path_now(), content_type="text")
                )
            buffer = []

        for child in body:
            tag = child.tag.split("}")[-1]

            if tag == "p":
                text = _para_text(child)
                style_el = child.find("w:pPr/w:pStyle", NS)
                style = (style_el.get(f"{{{NS['w']}}}val") if style_el is not None else "") or ""
                match = _HEADING_STYLE.match(style)
                is_title = style.lower() == "title"

                if (match or is_title) and text:
                    flush()
                    level = 1 if is_title else int(match.group(1))
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, text))
                    blocks.append(
                        Block(text=text, heading_path=path_now(),
                              content_type="heading", level=level)
                    )
                elif text:
                    buffer.append(text)
                else:
                    flush()  # empty paragraph = paragraph break

            elif tag == "tbl":
                flush()
                table = DocxLoader._parse_table(child)
                if table:
                    blocks.append(
                        Block(text=table, heading_path=path_now(), content_type="table")
                    )

        flush()
        return blocks

    @staticmethod
    def _parse_table(tbl: ET.Element) -> str:
        """Render a table as Markdown so the LLM can read its structure."""
        rows: list[list[str]] = []
        for tr in tbl.findall("w:tr", NS):
            cells = [
                " ".join(_para_text(p) for p in tc.findall("w:p", NS)).strip()
                for tc in tr.findall("w:tc", NS)
            ]
            if any(cells):
                rows.append(cells)
        if not rows:
            return ""
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        lines = ["| " + " | ".join(rows[0]) + " |",
                 "| " + " | ".join(["---"] * width) + " |"]
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(lines)


class PptxLoader:
    """PowerPoint loader. One heading per slide, plus speaker notes."""

    name = "pptx"
    extensions = (".pptx",)

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        blocks: list[Block] = []
        with _open_ooxml(path) as zf:
            props = _core_properties(zf)
            slides = sorted(
                (n for n in zf.namelist()
                 if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
                key=lambda n: int(m.group(1)) if (m := _SLIDE_NUM.search(n)) else 0,
            )
            if not slides:
                raise LoaderError(f"{path.name} contains no slides.")

            for index, slide_name in enumerate(slides, start=1):
                try:
                    root = ET.fromstring(zf.read(slide_name))
                except ET.ParseError as exc:
                    logger.warning("Skipping malformed slide %s: %s", slide_name, exc)
                    continue
                lines = self._shape_texts(root)
                if not lines:
                    continue
                # Convention: the first text box on a slide is its title.
                title = lines[0]
                heading_path = [f"Slide {index}: {title}"]
                blocks.append(
                    Block(text=title, page=index, heading_path=heading_path,
                          content_type="heading", level=1)
                )
                body = "\n".join(lines[1:]).strip()
                if body:
                    blocks.append(
                        Block(text=body, page=index, heading_path=heading_path,
                              content_type="text")
                    )
                notes = self._notes(zf, index)
                if notes:
                    blocks.append(
                        Block(text=notes, page=index, heading_path=heading_path,
                              content_type="text", extra={"kind": "speaker_notes"})
                    )

        text = "\n\n".join(b.text for b in blocks)
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="pptx",
            num_pages=len({b.page for b in blocks if b.page}),
            num_chars=len(text),
            checksum=checksum(text),
            title=props.get("title") or path.stem,
        )
        return LoadResult(blocks=blocks, metadata=meta)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _shape_texts(root: ET.Element) -> list[str]:
        """Text of each shape, one entry per shape, in document order."""
        out: list[str] = []
        for shape in root.iter():
            if shape.tag.split("}")[-1] != "txBody":
                continue
            paragraphs: list[str] = []
            for para in shape.findall("a:p", NS):
                runs = [t.text for t in para.iter(f"{{{NS['a']}}}t") if t.text]
                line = "".join(runs).strip()
                if line:
                    paragraphs.append(line)
            joined = "\n".join(paragraphs).strip()
            if joined:
                out.append(joined)
        return [clean_text(t) for t in out if t.strip()]

    @staticmethod
    def _notes(zf: zipfile.ZipFile, index: int) -> str:
        """Speaker notes for slide ``index``, if any."""
        name = f"ppt/notesSlides/notesSlide{index}.xml"
        try:
            root = ET.fromstring(zf.read(name))
        except (KeyError, ET.ParseError):
            return ""
        texts = [t.text for t in root.iter(f"{{{NS['a']}}}t") if t.text]
        note = clean_text(" ".join(texts)).strip()
        # PowerPoint stores the slide number as a lone numeric text run.
        return "" if note.isdigit() else note
