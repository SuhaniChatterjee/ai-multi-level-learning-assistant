"""Context-aware chunking.

The original implementation sliced text every N characters, which routinely cut
sentences — and even words — in half. That destroys the semantics an embedding
model needs, so retrieval quality suffers before the retriever even runs.

This module replaces that with a layered strategy:

1. **Structure first.** Blocks arriving from a loader already carry their
   heading breadcrumb and page number. Consecutive blocks under the same
   heading form a *section*, and chunks never span a section boundary.
2. **Sentence-aware packing.** Within a section, sentences are packed up to the
   target size. A chunk boundary always lands on a sentence boundary.
3. **Semantic splitting** (optional). Where a section is long and homogeneous,
   adjacent-sentence embedding similarity locates natural topic shifts.
4. **Heading injection.** Every chunk is prefixed with its breadcrumb so an
   isolated chunk still says what it is about.
5. **Parent-child.** Small children are embedded and searched; the larger parent
   is what the LLM reads ("small-to-big" retrieval).

Atomic blocks — tables, code fences, image captions — are never split.
"""

from __future__ import annotations

from typing import Protocol, Sequence

from backend.config.settings import ChunkingConfig
from backend.ingestion.base import Block
from backend.utils.observability import get_logger
from backend.utils.text import split_sentences
from backend.utils.types import Chunk, DocumentMetadata, stable_id

logger = get_logger(__name__)

# Content types that must survive intact; splitting them destroys their meaning.
_ATOMIC = {"table", "code", "image_caption"}


class _Embedder(Protocol):
    """Minimal embedder interface needed for semantic chunking."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class Chunker:
    """Turns loader blocks into retrievable :class:`Chunk` objects."""

    def __init__(self, config: ChunkingConfig | None = None,
                 embedder: _Embedder | None = None) -> None:
        self.config = config or ChunkingConfig()
        self.embedder = embedder

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def chunk(self, blocks: Sequence[Block], metadata: DocumentMetadata) -> list[Chunk]:
        """Chunk one document's blocks, preserving provenance on every chunk."""
        sections = self._group_sections(blocks)
        chunks: list[Chunk] = []
        index = 0

        for section in sections:
            for text, page, path, ctype in self._split_section(section):
                text = text.strip()
                if len(text) < self.config.min_chunk_chars and ctype not in _ATOMIC:
                    continue
                chunks.append(
                    self._make_chunk(text, metadata, page, path, ctype, index)
                )
                index += 1

        if self.config.parent_child_enabled:
            chunks = self._attach_parents(chunks)

        logger.info(
            "Chunked '%s' into %d chunks (strategy=%s, size=%d, overlap=%d)",
            metadata.filename, len(chunks), self._effective_strategy(blocks),
            self.config.chunk_size, self.config.chunk_overlap,
        )
        return chunks

    # ------------------------------------------------------------------ #
    # Sectioning
    # ------------------------------------------------------------------ #
    @staticmethod
    def _group_sections(blocks: Sequence[Block]) -> list[list[Block]]:
        """Group consecutive blocks sharing a heading path into sections.

        A heading block starts a new section and is carried along as its title.
        """
        sections: list[list[Block]] = []
        current: list[Block] = []
        current_key: tuple[str, ...] | None = None

        for block in blocks:
            if not block.text.strip():
                continue
            key = tuple(block.heading_path)
            if block.content_type == "heading" or (current_key is not None and key != current_key):
                if current:
                    sections.append(current)
                current = [block]
                current_key = key
            else:
                current.append(block)
                current_key = key
        if current:
            sections.append(current)
        return sections

    def _effective_strategy(self, blocks: Sequence[Block]) -> str:
        """Resolve ``strategy="auto"`` against the document's actual structure."""
        strategy = self.config.strategy
        if strategy != "auto":
            return strategy
        has_headings = any(b.content_type == "heading" for b in blocks)
        if has_headings:
            return "markdown"
        if self.embedder is not None:
            return "semantic"
        return "sentence"

    # ------------------------------------------------------------------ #
    # Splitting
    # ------------------------------------------------------------------ #
    def _split_section(
        self, section: Sequence[Block]
    ) -> list[tuple[str, int | None, list[str], str]]:
        """Split one section into ``(text, page, heading_path, content_type)``."""
        out: list[tuple[str, int | None, list[str], str]] = []
        heading_path = section[0].heading_path if section else []
        # A leading heading block becomes a prefix for its section's chunks.
        title = section[0].text if section and section[0].content_type == "heading" else None
        body_blocks = [b for b in section if b.content_type != "heading"]

        if not body_blocks:
            # Heading with no body: keep it, it is still a retrievable landmark.
            if title:
                out.append((title, section[0].page, heading_path, "heading"))
            return out

        for block in body_blocks:
            if block.content_type in _ATOMIC:
                # Never split; prefix with the heading for standalone context.
                text = f"{title}\n\n{block.text}" if title else block.text
                out.append((text, block.page, block.heading_path, block.content_type))
                continue

            for piece in self._split_text(block.text):
                text = f"{title}\n\n{piece}" if title else piece
                out.append((text, block.page, block.heading_path, "text"))
        return out

    def _split_text(self, text: str) -> list[str]:
        """Split free text into size-bounded, sentence-aligned pieces."""
        if len(text) <= self.config.chunk_size:
            return [text]

        strategy = self.config.strategy
        if strategy == "auto":
            # Topic-shift (semantic) boundaries when an embedder is available,
            # otherwise LangChain's recursive splitter, which prefers paragraph,
            # then line, then sentence boundaries.
            strategy = "semantic" if self.embedder is not None else "recursive"

        if strategy == "semantic" and self.embedder is not None:
            pieces = self._semantic_split(text)
            if pieces:
                return pieces
        if strategy == "recursive":
            pieces = self._recursive_split(text)
            if pieces:
                return pieces
        return self._sentence_pack(split_sentences(text))

    # -- sentence packing ------------------------------------------------ #
    def _sentence_pack(self, sentences: Sequence[str]) -> list[str]:
        """Greedily pack sentences to the target size with sentence overlap."""
        size, overlap = self.config.chunk_size, self.config.chunk_overlap
        chunks: list[str] = []
        current: list[str] = []
        length = 0

        for sentence in sentences:
            s_len = len(sentence) + 1
            # A single oversized sentence (tables flattened to text, run-on
            # PDF extraction) is split by LangChain's recursive splitter at the
            # best available boundary; plain word-wrap only if it is missing.
            if s_len > size * 1.5 and not current:
                chunks.extend(self._recursive_split(sentence) or self._wrap_words(sentence, size))
                continue
            if length + s_len > size and current:
                chunks.append(" ".join(current).strip())
                carry, carry_len = [], 0
                # Re-use trailing sentences as overlap for the next chunk.
                for prev in reversed(current):
                    if carry_len + len(prev) > overlap:
                        break
                    carry.insert(0, prev)
                    carry_len += len(prev) + 1
                current, length = carry, carry_len
            current.append(sentence)
            length += s_len

        if current:
            chunks.append(" ".join(current).strip())
        return [c for c in chunks if c.strip()]

    @staticmethod
    def _wrap_words(text: str, size: int) -> list[str]:
        """Last-resort wrap for a single sentence longer than a chunk."""
        words, out, buf, length = text.split(), [], [], 0
        for word in words:
            if length + len(word) + 1 > size and buf:
                out.append(" ".join(buf))
                buf, length = [], 0
            buf.append(word)
            length += len(word) + 1
        if buf:
            out.append(" ".join(buf))
        return out

    # -- recursive (LangChain) ------------------------------------------- #
    def _recursive_split(self, text: str) -> list[str]:
        """Use LangChain's RecursiveCharacterTextSplitter when available."""
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            return []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
            # Paragraph -> line -> sentence -> clause -> word. The empty string
            # is the final fallback and is what causes mid-word cuts, so it sits
            # last and is only reached for pathological input.
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        )
        return [c for c in splitter.split_text(text) if c.strip()]

    # -- semantic --------------------------------------------------------- #
    def _semantic_split(self, text: str) -> list[str]:
        """Split at topic shifts detected by adjacent-sentence similarity.

        Sentences are embedded in buffered groups; the cosine distance between
        consecutive groups is computed, and the highest-distance positions
        (above a configurable percentile) become chunk boundaries.
        """
        sentences = split_sentences(text)
        if len(sentences) < 4 or self.embedder is None:
            return []

        try:
            import numpy as np

            buffer = max(0, self.config.semantic_buffer_sentences)
            grouped = [
                " ".join(sentences[max(0, i - buffer): i + buffer + 1])
                for i in range(len(sentences))
            ]
            vectors = np.asarray(self.embedder.embed_documents(grouped), dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.clip(norms, 1e-8, None)
            # Cosine distance between each adjacent pair.
            distances = 1.0 - np.sum(vectors[:-1] * vectors[1:], axis=1)
            if distances.size == 0:
                return []
            threshold = float(np.percentile(distances, self.config.semantic_breakpoint_percentile))
            breakpoints = [i for i, d in enumerate(distances) if d >= threshold]
        except Exception as exc:  # noqa: BLE001 - never fail ingestion on this
            logger.debug("Semantic chunking failed (%s); using sentence packing.", exc)
            return []

        # Materialise groups, then re-pack so no group exceeds the size budget.
        chunks: list[str] = []
        start = 0
        for bp in breakpoints + [len(sentences) - 1]:
            group = sentences[start: bp + 1]
            if not group:
                continue
            candidate = " ".join(group).strip()
            if len(candidate) > self.config.chunk_size:
                chunks.extend(self._sentence_pack(group))
            elif candidate:
                chunks.append(candidate)
            start = bp + 1
        return [c for c in chunks if c.strip()]

    # ------------------------------------------------------------------ #
    # Chunk construction
    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_chunk(text: str, meta: DocumentMetadata, page: int | None,
                    heading_path: list[str], content_type: str, index: int) -> Chunk:
        return Chunk(
            chunk_id=stable_id(meta.document_id, str(index), text[:200]),
            document_id=meta.document_id,
            text=text,
            filename=meta.filename,
            source=meta.source,
            page=page,
            heading=heading_path[-1] if heading_path else None,
            section=" > ".join(heading_path) if heading_path else None,
            chunk_index=index,
            content_type=content_type,
            ingested_at=meta.ingested_at,
        )

    def _attach_parents(self, chunks: list[Chunk]) -> list[Chunk]:
        """Group neighbouring chunks into parents for small-to-big retrieval.

        Children keep their own (small, precise) text for embedding; each child
        also carries the concatenated parent text, which is what the prompt
        builder actually shows the LLM.
        """
        if not chunks:
            return chunks

        parent_size = max(self.config.parent_chunk_size, self.config.chunk_size)
        group: list[Chunk] = []
        length = 0

        def close(group: list[Chunk]) -> None:
            if not group:
                return
            parent_text = "\n\n".join(c.text for c in group)
            parent_id = stable_id("parent", group[0].chunk_id, str(len(group)))
            for child in group:
                child.parent_id = parent_id
                child.parent_text = parent_text

        for chunk in chunks:
            # Parents never span a section boundary.
            same_section = bool(group) and group[-1].section == chunk.section
            if group and (length + len(chunk.text) > parent_size or not same_section):
                close(group)
                group, length = [], 0
            group.append(chunk)
            length += len(chunk.text)
        close(group)
        return chunks
