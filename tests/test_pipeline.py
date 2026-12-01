"""Tests for citations, groundedness, prompts, memory and the extractive path."""

from __future__ import annotations

import pytest

from backend.config.settings import CompressionConfig, MemoryConfig, load_config
from backend.memory.conversation import ConversationMemory
from backend.pipelines.citations import (
    build_citations,
    extract_markers,
    groundedness,
    is_grounded,
    renumber_answer,
)
from backend.pipelines.compression import ContextCompressor
from backend.pipelines.extractive import ExtractiveAnswerer, is_degenerate
from backend.pipelines.query_transform import QueryTransformer
from backend.prompts.templates import (
    MODES,
    REFUSAL,
    build_messages,
    format_context,
    get_mode,
    get_prompt_template,
    list_modes,
)
from backend.utils.types import Chunk, ScoredChunk


@pytest.fixture
def scored(sample_chunks) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=c, score=1.0 - i * 0.1, rerank_score=3.0 - i)
        for i, c in enumerate(sample_chunks)
    ]


# --------------------------------------------------------------------------- #
class TestCitationExtraction:
    @pytest.mark.parametrize("answer,expected", [
        ("Uses backprop [1].", [1]),
        ("Both apply [1][2].", [1, 2]),
        ("Combined [1, 3].", [1, 3]),
        ("Repeated [2] and again [2].", [2]),
        ("No citations here.", []),
    ])
    def test_extract_markers(self, answer, expected):
        assert extract_markers(answer) == expected

    def test_builds_citations_with_provenance(self, scored):
        citations = build_citations("Gradients flow backwards [1].", scored)
        assert len(citations) == 1
        citation = citations[0]
        assert citation.marker == "[1]"
        assert citation.document == "ml.pdf"
        assert citation.page == 1
        assert citation.section == "Guide > Section 0"
        assert 0.0 <= citation.confidence <= 1.0
        assert citation.snippet

    def test_drops_out_of_range_markers(self, scored):
        """A hallucinated document number must not attach to the wrong source."""
        assert build_citations("Claim [99].", scored) == []

    def test_include_uncited_adds_remaining(self, scored):
        citations = build_citations("Claim [1].", scored, include_uncited=True)
        assert len(citations) == len(scored)

    def test_renumber_strips_invalid(self, scored):
        assert "[99]" not in renumber_answer("A [1] and B [99].", scored)
        assert "[1]" in renumber_answer("A [1] and B [99].", scored)


class TestGroundedness:
    def test_high_for_grounded_answer(self, scored):
        answer = ("Backpropagation computes gradients of the loss with respect to "
                  "each weight using the chain rule.")
        assert groundedness(answer, scored) > 0.8
        assert is_grounded(answer, scored)

    def test_low_for_hallucination(self, scored):
        answer = ("The Treaty of Westphalia established Byzantine maritime "
                  "jurisprudence across Mediterranean provinces.")
        assert groundedness(answer, scored) < 0.4
        assert not is_grounded(answer, scored)

    def test_refusal_counts_as_grounded(self, scored):
        assert groundedness(REFUSAL, scored) == 1.0

    def test_no_context_is_zero(self):
        assert groundedness("Some claim about things.", []) == 0.0


# --------------------------------------------------------------------------- #
class TestDegenerateDetection:
    @pytest.mark.parametrize("answer,expect", [
        ("", True),
        ("Hybrid retrieval", True),                       # too short
        ("the the the the the the the the the the the the", True),
        ("=== ||| >>> ### @@@ %%% *** !!! ??? ~~~ ^^^", True),
        ("Hybrid retrieval combines dense vector search with BM25 keyword "
         "matching, covering both semantic and exact-token queries.", False),
    ])
    def test_detects(self, answer, expect):
        degenerate, _ = is_degenerate(answer, "What is hybrid retrieval?")
        assert degenerate is expect

    def test_refusal_is_not_degenerate(self):
        degenerate, _ = is_degenerate(REFUSAL, "Anything?")
        assert not degenerate

    def test_question_echo_is_degenerate(self):
        question = "What is hybrid retrieval and why does it help so much here?"
        degenerate, _ = is_degenerate(question, question)
        assert degenerate


class TestExtractiveAnswerer:
    def test_produces_cited_answer(self, scored, fake_embedder):
        answer = ExtractiveAnswerer(fake_embedder).answer(
            "How are gradients computed?", scored, mode="College"
        )
        assert answer and answer != REFUSAL
        assert "[" in answer and "]" in answer

    def test_is_always_grounded(self, scored, fake_embedder):
        """Every sentence is verbatim from a source, so grounding is structural."""
        answer = ExtractiveAnswerer(fake_embedder).answer(
            "How are gradients computed?", scored, mode="College"
        )
        assert groundedness(answer, scored) > 0.9

    def test_interview_mode_uses_bullets(self, scored, fake_embedder):
        answer = ExtractiveAnswerer(fake_embedder).answer(
            "How are gradients computed?", scored, mode="Interview"
        )
        assert answer.lstrip().startswith("-")

    def test_no_context_refuses(self, fake_embedder):
        assert ExtractiveAnswerer(fake_embedder).answer("Anything?", []) == REFUSAL


# --------------------------------------------------------------------------- #
class TestPrompts:
    def test_all_modes_available(self):
        keys = {m["key"] for m in list_modes()}
        assert {"ELI5", "College", "Interview"} <= keys       # original three
        assert {"School", "Research", "Teacher", "Coding Mentor"} <= keys

    def test_legacy_api_preserved(self):
        """backend.prompt_templates.get_prompt_template must still work."""
        from backend.prompt_templates import get_prompt_template as legacy

        for level in ("ELI5", "College", "Interview"):
            assert isinstance(legacy(level), str) and legacy(level)

    def test_unknown_mode_falls_back(self):
        assert get_mode("nonsense").key == "College"

    def test_mode_lookup_is_case_insensitive(self):
        assert get_mode("eli5").key == "ELI5"

    def test_prompt_contains_grounding_rules(self):
        prompt = get_prompt_template("College")
        assert "ONLY" in prompt
        assert REFUSAL in prompt

    def test_context_is_numbered_and_fenced(self, scored):
        context = format_context(scored[:3])
        assert '<document id="1"' in context
        assert '<document id="3"' in context
        assert "</document>" in context

    def test_context_respects_budget(self, scored):
        assert len(format_context(scored, max_chars=200)) < 600

    def test_messages_include_history(self, scored):
        messages = build_messages(
            "Why?", scored, mode="College",
            history=[{"role": "user", "content": "What is backprop?"},
                     {"role": "assistant", "content": "It computes gradients."}],
        )
        assert messages[0]["role"] == "system"
        assert any(m["content"] == "What is backprop?" for m in messages)
        assert messages[-1]["role"] == "user"

    def test_messages_warn_about_untrusted_context(self, scored):
        messages = build_messages("Why?", scored, mode="College")
        assert "untrusted" in messages[-1]["content"].lower()


# --------------------------------------------------------------------------- #
class TestQueryTransformer:
    def test_detects_chitchat(self):
        transformer = QueryTransformer()
        for greeting in ("hi", "hello", "thanks", "ok"):
            assert transformer.is_chitchat(greeting)
        assert not transformer.is_chitchat("What is backpropagation?")

    def test_expands_acronyms(self):
        expanded = QueryTransformer.expand("what is rag and nlp")
        assert "retrieval augmented generation" in expanded.lower()

    def test_extracts_page_filter(self):
        cleaned, filters = QueryTransformer.extract_filters("What is on page 7?")
        assert filters == {"page": 7}
        assert "page 7" not in cleaned

    def test_extracts_filename_filter(self):
        _, filters = QueryTransformer.extract_filters("Summarise in notes.pdf please")
        assert filters.get("filename") == "notes.pdf"

    def test_no_filters_when_absent(self):
        cleaned, filters = QueryTransformer.extract_filters("What is backprop?")
        assert filters == {}
        assert cleaned == "What is backprop?"

    def test_transform_without_llm_is_safe(self):
        result = QueryTransformer(llm=None).transform("What is hybrid retrieval?")
        assert result.primary
        assert result.queries

    def test_rewrite_without_llm_returns_original(self):
        transformer = QueryTransformer(llm=None)
        assert transformer.rewrite("Why is that?", [{"role": "user", "content": "x"}]) \
            == "Why is that?"


# --------------------------------------------------------------------------- #
class TestCompression:
    def test_keeps_relevant_sentences(self, fake_embedder):
        chunk = Chunk(
            chunk_id="c", document_id="d",
            text=("Gradient descent updates weights using the gradient. "
                  "The cafeteria serves lunch at noon on weekdays. "
                  "The learning rate scales each update step."),
        )
        compressor = ContextCompressor(
            CompressionConfig(sentence_threshold=0.05), fake_embedder
        )
        result = compressor.compress("gradient learning rate", [ScoredChunk(chunk=chunk)])
        assert len(result) == 1

    def test_disabled_passes_through(self, scored, fake_embedder):
        compressor = ContextCompressor(CompressionConfig(enabled=False), fake_embedder)
        assert len(compressor.compress("anything", scored)) == len(scored)

    def test_enforces_total_budget(self, scored, fake_embedder):
        compressor = ContextCompressor(
            CompressionConfig(enabled=True, max_context_chars=150), fake_embedder
        )
        result = compressor.compress("gradients", scored)
        assert sum(len(c.chunk.context_text) for c in result) <= 300

    def test_does_not_mutate_indexed_chunk(self, fake_embedder):
        """Compression must not corrupt the stored chunk used for citations."""
        chunk = Chunk(chunk_id="c", document_id="d",
                      text="Alpha relevant sentence. Beta unrelated sentence. "
                           "Gamma another unrelated one here.")
        original = chunk.text
        ContextCompressor(CompressionConfig(sentence_threshold=0.9),
                          fake_embedder).compress("alpha", [ScoredChunk(chunk=chunk)])
        assert chunk.text == original


# --------------------------------------------------------------------------- #
class TestMemory:
    def test_window_keeps_recent_turns(self):
        memory = ConversationMemory(MemoryConfig(window_turns=2, summarize_older=False))
        for i in range(6):
            memory.add_user(f"Question {i}")
            memory.add_assistant(f"Answer {i}")
        history = memory.history()
        assert len(history) <= 4
        assert "Question 5" in history[-2]["content"]

    def test_summarises_older_turns(self):
        memory = ConversationMemory(MemoryConfig(window_turns=1, summarize_older=True))
        for i in range(5):
            memory.add_user(f"Explain topic {i}")
            memory.add_assistant(f"Topic {i} works like this.")
        assert memory.summary

    def test_round_trip_serialisation(self):
        memory = ConversationMemory(MemoryConfig())
        memory.add_user("What is RAG?")
        memory.add_assistant("Retrieval augmented generation.", [{"marker": "[1]"}])
        restored = ConversationMemory.from_dict(memory.to_dict(), MemoryConfig())
        assert len(restored.turns()) == 2
        assert restored.turns()[1].citations

    def test_disabled_returns_empty(self):
        memory = ConversationMemory(MemoryConfig(enabled=False))
        memory.add_user("hi")
        assert memory.history() == []


# --------------------------------------------------------------------------- #
class TestConfig:
    def test_env_overrides_are_typed(self):
        config = load_config(env={
            "RAG_RETRIEVAL__TOP_K": "37",
            "RAG_CHUNKING__PARENT_CHILD_ENABLED": "false",
            "RAG_LLM__TEMPERATURE": "0.15",
        })
        assert config.retrieval.top_k == 37 and isinstance(config.retrieval.top_k, int)
        assert config.chunking.parent_child_enabled is False
        assert config.llm.temperature == pytest.approx(0.15)

    def test_unknown_keys_are_ignored(self):
        config = load_config(overrides={"retrieval": {"nonexistent_field": 1}})
        assert config.retrieval.top_k > 0

    def test_summary_has_key_fields(self):
        summary = load_config(env={}).summary()
        for key in ("embedding_model", "llm_provider", "chunk_size", "top_k"):
            assert key in summary



def test_renumber_answer_keeps_paragraphs_and_lists():
    """Line breaks carry the answer's structure (paragraphs, titles, bullets);
    renumbering citations must not flatten them into one block."""
    from backend.pipelines.citations import renumber_answer
    from backend.utils.types import Chunk, ScoredChunk

    chunks = [ScoredChunk(chunk=Chunk(chunk_id="c1", document_id="d", text="x"))]
    answer = "**Mechanism**\nFirst point [1].\n\n- bullet [1]\n- bullet two [7]\n\n\n\nEnd [1]."
    out = renumber_answer(answer, chunks)
    assert out == "**Mechanism**\nFirst point [1].\n\n- bullet [1]\n- bullet two\n\nEnd [1]."
