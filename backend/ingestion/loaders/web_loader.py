"""HTML file and web URL loaders.

All HTML is sanitised before parsing (scripts, handlers and inline JS URIs are
stripped) and URL fetching is guarded against SSRF by
:func:`backend.utils.security.validate_url`.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.ingestion.base import Block, LoaderError, LoadResult, checksum
from backend.utils.observability import get_logger
from backend.utils.security import sanitize_html, validate_url
from backend.utils.text import clean_text
from backend.utils.types import DocumentMetadata

logger = get_logger(__name__)

_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCK_TAGS = {"p", "li", "blockquote", "pre", "figcaption", "td", "th", "dd", "dt"}
_SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript"}


_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _extract_title(html: str) -> str | None:
    """Read <title> from the raw markup.

    Sanitisation strips <head> and <title> (they are not in the allow-list), so
    the title must be captured *before* cleaning or it is lost. Only the text is
    kept, and it is escaped downstream, so this cannot reintroduce markup.
    """
    match = _TITLE_RE.search(html)
    if not match:
        return None
    title = clean_text(re.sub(r"<[^>]+>", " ", match.group(1)))
    return title or None


def parse_html(html: str) -> tuple[list[Block], str | None]:
    """Convert HTML into heading-aware blocks. Returns ``(blocks, title)``."""
    title = _extract_title(html)
    cleaned = sanitize_html(html)
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover
        raise LoaderError("beautifulsoup4 is required to parse HTML.") from exc

    # lxml is installed and much faster; html.parser is the stdlib fallback.
    try:
        soup = BeautifulSoup(cleaned, "lxml")
    except Exception:  # noqa: BLE001
        soup = BeautifulSoup(cleaned, "html.parser")

    if title is None and soup.title:
        title = soup.title.get_text(strip=True) or None

    for tag in soup(list(_SKIP_TAGS)):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks: list[Block] = []
    heading_stack: list[tuple[int, str]] = []
    seen: set[str] = set()

    for element in root.find_all(list(_HEADING_TAGS) + list(_BLOCK_TAGS) + ["table"]):
        name = element.name.lower()

        if name == "table":
            table = _table_to_markdown(element)
            if table:
                blocks.append(
                    Block(text=table, heading_path=[t for _, t in heading_stack],
                          content_type="table")
                )
            continue

        text = clean_text(element.get_text(" ", strip=True))
        if not text or len(text) < 2:
            continue

        if name in _HEADING_TAGS:
            level = _HEADING_TAGS[name]
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            blocks.append(
                Block(text=text, heading_path=[t for _, t in heading_stack],
                      content_type="heading", level=level)
            )
        else:
            # Nested block tags (e.g. <li> inside <td>) yield duplicates.
            key = f"{name}:{text}"
            if key in seen:
                continue
            seen.add(key)
            blocks.append(
                Block(text=text, heading_path=[t for _, t in heading_stack],
                      content_type="code" if name == "pre" else "text")
            )

    return blocks, title


def _table_to_markdown(table) -> str:  # type: ignore[no-untyped-def]
    """Render an HTML table as Markdown."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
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


class HTMLLoader:
    """Loader for local ``.html`` / ``.htm`` files."""

    name = "html"
    extensions = (".html", ".htm")

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise LoaderError(f"Cannot read {path.name}: {exc}") from exc
        blocks, title = parse_html(raw)
        text = "\n\n".join(b.text for b in blocks)
        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="html",
            num_chars=len(text),
            checksum=checksum(text),
            title=title or path.stem,
        )
        return LoadResult(blocks=blocks, metadata=meta)


class WebLoader:
    """Fetches a URL and extracts its readable content.

    Not a ``Loader`` in the path-based sense — the ingestion service calls
    :meth:`load_url` directly.
    """

    name = "web"
    extensions: tuple[str, ...] = ()

    def can_handle(self, path: Path) -> bool:
        return False

    def load_url(self, url: str, *, document_id: str, timeout: float = 20.0,
                 max_bytes: int = 10_000_000) -> LoadResult:
        url = validate_url(url)
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            raise LoaderError("The 'requests' package is required for URL ingestion.") from exc

        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "ConceptTutor/1.0 (+local RAG ingestion)"},
                stream=True,
            )
            response.raise_for_status()
            declared = int(response.headers.get("Content-Length") or 0)
            if declared and declared > max_bytes:
                raise LoaderError(f"{url} is {declared / 1e6:.1f} MB, exceeding the limit.")
            # Stream with a hard cap so a chunked response cannot exhaust memory.
            body = b""
            for chunk in response.iter_content(65536):
                body += chunk
                if len(body) > max_bytes:
                    raise LoaderError(f"{url} exceeded the {max_bytes / 1e6:.0f} MB download limit.")
            encoding = response.encoding or "utf-8"
        except LoaderError:
            raise
        except Exception as exc:  # noqa: BLE001 - requests raises many types
            raise LoaderError(f"Failed to fetch {url}: {exc}") from exc

        html = body.decode(encoding, errors="replace")
        blocks, title = parse_html(html)
        text = "\n\n".join(b.text for b in blocks)
        if not text.strip():
            raise LoaderError(f"No readable text extracted from {url}.")

        from urllib.parse import urlparse

        meta = DocumentMetadata(
            document_id=document_id,
            filename=title or urlparse(url).path.rsplit("/", 1)[-1] or urlparse(url).netloc,
            source=url,
            content_type="web",
            num_chars=len(text),
            checksum=checksum(text),
            title=title,
            extra={"url": url},
        )
        return LoadResult(blocks=blocks, metadata=meta)
