"""Tests for loaders and context-aware chunking."""

from __future__ import annotations

import zipfile

import pytest

from backend.config.settings import ChunkingConfig
from backend.ingestion.base import Block
from backend.ingestion.chunking import Chunker
from backend.ingestion.loaders import default_registry
from backend.ingestion.loaders.tabular_loader import CSVLoader
from backend.ingestion.loaders.text_loader import MarkdownLoader, TextLoader
from backend.ingestion.loaders.web_loader import parse_html
from backend.utils.text import split_sentences
from backend.utils.types import DocumentMetadata

MARKDOWN = """# Machine Learning

Machine learning builds models from data. It generalises to unseen examples.

## Training

Training minimises a loss function. Gradient descent is the usual method.

### Regularisation

Regularisation penalises complexity. It reduces overfitting on small datasets.

## Tables

| Model | Accuracy |
| --- | --- |
| Linear | 0.81 |
| Forest | 0.93 |

```python
def fit(x, y):
    return model
```
"""


def _meta(name: str = "test.md") -> DocumentMetadata:
    return DocumentMetadata(document_id="d1", filename=name, source=name,
                            content_type="markdown")


# --------------------------------------------------------------------------- #
class TestMarkdownLoader:
    def test_builds_heading_hierarchy(self):
        blocks = MarkdownLoader.parse(MARKDOWN)
        sections = {b.section for b in blocks if b.section}
        assert "Machine Learning > Training > Regularisation" in sections

    def test_detects_headings(self):
        blocks = MarkdownLoader.parse(MARKDOWN)
        headings = [b.text for b in blocks if b.content_type == "heading"]
        assert headings == ["Machine Learning", "Training", "Regularisation", "Tables"]

    def test_code_fence_kept_whole(self):
        blocks = MarkdownLoader.parse(MARKDOWN)
        code = [b for b in blocks if b.content_type == "code"]
        assert code and "def fit" in code[0].text and "return model" in code[0].text

    def test_table_detected(self):
        blocks = MarkdownLoader.parse(MARKDOWN)
        tables = [b for b in blocks if b.content_type == "table"]
        assert tables and "Linear" in tables[0].text and "Forest" in tables[0].text

    def test_prose_with_pipe_is_not_a_table(self):
        blocks = MarkdownLoader.parse("Use a | b for alternation in regex.\n")
        assert not any(b.content_type == "table" for b in blocks)

    def test_setext_headings(self):
        blocks = MarkdownLoader.parse("Title\n=====\n\nBody text here.\n")
        assert any(b.content_type == "heading" and b.text == "Title" for b in blocks)


class TestTextLoader:
    def test_paragraph_blocks(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
        result = TextLoader().load(path, document_id="d", source=str(path))
        assert len(result.blocks) == 2
        assert result.metadata.checksum

    def test_handles_latin1(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_bytes("caf\xe9 na\xefve".encode("latin-1"))
        assert TextLoader().load(path, document_id="d", source="a").blocks


class TestCSVLoader:
    def test_repeats_header_in_each_block(self, tmp_path):
        path = tmp_path / "d.csv"
        rows = "\n".join(f"r{i},{i},x{i}" for i in range(45))
        path.write_text(f"name,value,tag\n{rows}\n", encoding="utf-8")
        result = CSVLoader().load(path, document_id="d", source=str(path))
        tables = [b for b in result.blocks if b.content_type == "table"]
        assert len(tables) >= 2
        # Every block must be self-describing.
        assert all("name | value | tag" in b.text for b in tables)

    def test_detects_tsv(self, tmp_path):
        path = tmp_path / "d.tsv"
        path.write_text("a\tb\n1\t2\n3\t4\n", encoding="utf-8")
        result = CSVLoader().load(path, document_id="d", source=str(path))
        assert result.metadata.extra["columns"] == ["a", "b"]


class TestHTMLParsing:
    def test_strips_scripts(self):
        blocks, _ = parse_html(
            "<html><body><h1>Title</h1><script>alert('xss')</script>"
            "<p>Real content here.</p></body></html>"
        )
        text = " ".join(b.text for b in blocks)
        assert "Real content" in text
        assert "alert" not in text

    def test_extracts_title_and_headings(self):
        blocks, title = parse_html(
            "<html><head><title>Doc</title></head><body>"
            "<h1>Top</h1><p>Body paragraph text.</p></body></html>"
        )
        assert title == "Doc"
        assert any(b.content_type == "heading" for b in blocks)

    def test_table_to_markdown(self):
        blocks, _ = parse_html(
            "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
        )
        tables = [b for b in blocks if b.content_type == "table"]
        assert tables and "| A | B |" in tables[0].text


class TestOfficeLoaders:
    def test_rejects_non_zip(self, tmp_path):
        from backend.ingestion.base import LoaderError
        from backend.ingestion.loaders.office_loader import DocxLoader

        path = tmp_path / "fake.docx"
        path.write_bytes(b"not a zip file at all")
        with pytest.raises(LoaderError):
            DocxLoader().load(path, document_id="d", source="fake")

    def test_parses_minimal_docx(self, tmp_path):
        """Build a minimal OOXML package and confirm the stdlib parser reads it."""
        from backend.ingestion.loaders.office_loader import DocxLoader

        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        document = f"""<?xml version="1.0"?>
        <w:document xmlns:w="{ns}"><w:body>
          <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
            <w:r><w:t>Chapter One</w:t></w:r></w:p>
          <w:p><w:r><w:t>Body text of the chapter.</w:t></w:r></w:p>
        </w:body></w:document>"""
        path = tmp_path / "d.docx"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("word/document.xml", document)

        result = DocxLoader().load(path, document_id="d", source=str(path))
        assert any(b.content_type == "heading" and b.text == "Chapter One"
                   for b in result.blocks)
        assert any("Body text" in b.text for b in result.blocks)


class TestRegistry:
    def test_covers_expected_formats(self):
        extensions = default_registry().supported_extensions()
        for expected in (".pdf", ".docx", ".pptx", ".md", ".html", ".csv", ".txt", ".png"):
            assert expected in extensions

    def test_unknown_extension_raises(self, tmp_path):
        from backend.ingestion.base import LoaderError

        with pytest.raises(LoaderError):
            default_registry().for_path(tmp_path / "file.xyz")


# --------------------------------------------------------------------------- #
class TestChunker:
    def test_preserves_heading_breadcrumbs(self):
        chunks = Chunker(ChunkingConfig(chunk_size=300)).chunk(
            MarkdownLoader.parse(MARKDOWN), _meta()
        )
        assert any(c.section and "Regularisation" in c.section for c in chunks)

    def test_never_splits_tables(self):
        chunks = Chunker(ChunkingConfig(chunk_size=120, chunk_overlap=20)).chunk(
            MarkdownLoader.parse(MARKDOWN), _meta()
        )
        table = [c for c in chunks if c.content_type == "table"]
        assert table
        assert "Linear" in table[0].text and "Forest" in table[0].text

    def test_never_splits_code(self):
        chunks = Chunker(ChunkingConfig(chunk_size=60, chunk_overlap=10)).chunk(
            MarkdownLoader.parse(MARKDOWN), _meta()
        )
        code = [c for c in chunks if c.content_type == "code"]
        assert code and "def fit" in code[0].text

    def test_chunks_end_on_sentence_boundaries(self):
        """The core failure of fixed-size chunking: cutting mid-sentence."""
        text = " ".join(f"This is sentence number {i} in the document." for i in range(60))
        chunks = Chunker(ChunkingConfig(chunk_size=200, chunk_overlap=40,
                                        strategy="sentence")).chunk(
            [Block(text=text)], _meta("t.txt")
        )
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.text.rstrip().endswith(("." , "!", "?")), chunk.text[-60:]

    def test_respects_chunk_size(self):
        text = " ".join(f"Sentence {i} carries some content here." for i in range(120))
        config = ChunkingConfig(chunk_size=250, chunk_overlap=50, strategy="sentence")
        chunks = Chunker(config).chunk([Block(text=text)], _meta("t.txt"))
        # Allow overshoot for a single long trailing sentence.
        assert all(len(c.text) <= config.chunk_size * 1.6 for c in chunks)

    def test_parent_child_linking(self):
        chunks = Chunker(ChunkingConfig(chunk_size=200, parent_child_enabled=True)).chunk(
            MarkdownLoader.parse(MARKDOWN), _meta()
        )
        assert all(c.parent_id for c in chunks)
        assert any(c.parent_text and len(c.parent_text) >= len(c.text) for c in chunks)

    def test_context_text_prefers_parent(self):
        chunks = Chunker(ChunkingConfig(chunk_size=200)).chunk(
            MarkdownLoader.parse(MARKDOWN), _meta()
        )
        chunk = chunks[0]
        assert chunk.context_text == (chunk.parent_text or chunk.text)

    def test_stable_ids_across_runs(self):
        blocks = MarkdownLoader.parse(MARKDOWN)
        first = Chunker(ChunkingConfig()).chunk(blocks, _meta())
        second = Chunker(ChunkingConfig()).chunk(blocks, _meta())
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]

    def test_empty_input(self):
        assert Chunker(ChunkingConfig()).chunk([], _meta()) == []

    def test_citation_label(self):
        chunks = Chunker(ChunkingConfig()).chunk(MarkdownLoader.parse(MARKDOWN), _meta())
        assert "test.md" in chunks[0].citation_label


class TestSentenceSplitting:
    def test_handles_abbreviations(self):
        sentences = split_sentences("Dr. Smith works at Acme Inc. He arrives at 9 a.m.")
        assert len(sentences) <= 2

    def test_splits_normal_sentences(self):
        assert len(split_sentences("One. Two. Three.")) == 3

    def test_empty(self):
        assert split_sentences("") == []
