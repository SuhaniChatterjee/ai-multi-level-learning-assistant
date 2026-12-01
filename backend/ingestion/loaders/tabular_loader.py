"""CSV / TSV loader.

Tabular data is a poor fit for naive text chunking: splitting a table mid-row
destroys the header association that makes rows meaningful. This loader instead
emits *row-group* blocks that each repeat the header, so any retrieved chunk is
self-describing.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from backend.ingestion.base import Block, LoaderError, LoadResult, checksum
from backend.utils.observability import get_logger
from backend.utils.types import DocumentMetadata

logger = get_logger(__name__)

# Rows bundled into one block. Small enough to stay retrievable, large enough
# to give the model comparative context.
_ROWS_PER_BLOCK = 20
_MAX_ROWS = 20_000


class CSVLoader:
    """Loader for delimited text files."""

    name = "csv"
    extensions = (".csv", ".tsv")

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load(self, path: Path, *, document_id: str, source: str) -> LoadResult:
        raw = self._read(path)
        delimiter = self._sniff(raw, path.suffix.lower())
        try:
            reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
            rows = [r for _, r in zip(range(_MAX_ROWS + 1), reader)]
        except csv.Error as exc:
            raise LoaderError(f"Cannot parse {path.name}: {exc}") from exc

        if not rows:
            raise LoaderError(f"{path.name} is empty.")

        truncated = len(rows) > _MAX_ROWS
        rows = rows[:_MAX_ROWS]
        header, data_rows = rows[0], rows[1:]

        blocks: list[Block] = [
            Block(
                text=f"Table: {path.stem}\nColumns: {', '.join(h for h in header if h)}",
                heading_path=[path.stem],
                content_type="heading",
                level=1,
            )
        ]

        for start in range(0, len(data_rows), _ROWS_PER_BLOCK):
            group = data_rows[start:start + _ROWS_PER_BLOCK]
            # Repeat the header in every block so the rows remain interpretable.
            lines = ["| " + " | ".join(header) + " |",
                     "| " + " | ".join(["---"] * len(header)) + " |"]
            for row in group:
                padded = (row + [""] * len(header))[:len(header)]
                lines.append("| " + " | ".join(c.replace("|", "\\|") for c in padded) + " |")
            blocks.append(
                Block(
                    text="\n".join(lines),
                    heading_path=[path.stem],
                    content_type="table",
                    extra={"rows": f"{start + 2}-{start + len(group) + 1}"},
                )
            )

        if truncated:
            logger.warning("%s truncated to %d rows.", path.name, _MAX_ROWS)

        meta = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            source=source,
            content_type="csv",
            num_chars=len(raw),
            checksum=checksum(raw),
            title=path.stem,
            extra={"columns": [h for h in header if h],
                   "row_count": len(data_rows),
                   "truncated": truncated},
        )
        return LoadResult(blocks=blocks, metadata=meta)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _read(path: Path) -> str:
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
            except OSError as exc:
                raise LoaderError(f"Cannot read {path.name}: {exc}") from exc
        raise LoaderError(f"Cannot decode {path.name}.")

    @staticmethod
    def _sniff(raw: str, suffix: str) -> str:
        """Detect the delimiter, defaulting by extension."""
        default = "\t" if suffix == ".tsv" else ","
        sample = raw[:8192]
        try:
            return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            return default
