"""Hosted LLM provider, ONNX cross-encoder reranking, and mode-aware grounding.

All model- and network-free: the LangChain chat model and ONNX sessions are faked.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.config.settings import LLMConfig, RerankerConfig
from backend.llm import HostedChatProvider, build_llm, hosted_api_key
from backend.llm.base import Message
from backend.pipelines.citations import groundedness
from backend.pipelines.rag import GROUNDEDNESS_THRESHOLD, grounding_threshold
from backend.reranker import reranker as reranker_module
from backend.reranker.onnx_cross_encoder import OnnxCrossEncoderReranker
from backend.utils.types import Chunk, ScoredChunk

MESSAGES = [Message("system", "Be brief."), Message("user", "What is RAG?")]


class FakeChatModel:
    """Stands in for LangChain's ChatOpenAI: records calls, returns canned output."""

    def __init__(self, reply="", chunks=(), error=None):
        self.reply, self.chunks, self.error = reply, list(chunks), error
        self.bound = {}
        self.received = None

    def bind(self, **kwargs):
        self.bound = kwargs
        return self

    def invoke(self, messages):
        self.received = messages
        if self.error:
            raise self.error
        from langchain_core.messages import AIMessage

        return AIMessage(
            content=self.reply,
            usage_metadata={"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
            response_metadata={"finish_reason": "stop"},
        )

    def stream(self, messages):
        self.received = messages
        from langchain_core.messages import AIMessageChunk

        for token in self.chunks:
            yield AIMessageChunk(content=token)


@pytest.fixture
def no_keys(monkeypatch):
    for name in ("LLM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- #
# Hosted provider
# --------------------------------------------------------------------------- #
def test_key_lookup_prefers_llm_api_key(monkeypatch, no_keys):
    assert hosted_api_key() is None
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert hosted_api_key() == "g-key"
    monkeypatch.setenv("LLM_API_KEY", "generic")
    assert hosted_api_key() == "generic"


def test_unavailable_without_key(no_keys):
    assert HostedChatProvider(LLMConfig()).is_available() is False


def test_generate_uses_langchain_chat_model():
    from langchain_core.messages import HumanMessage, SystemMessage

    fake = FakeChatModel(reply=" RAG grounds answers. ")
    provider = HostedChatProvider(LLMConfig(api_model="m-1"), api_key="secret", chat_model=fake)
    result = provider.generate(MESSAGES, temperature=0.5, max_new_tokens=64)

    assert result.text == "RAG grounds answers."
    assert result.error is None and result.completion_tokens == 4
    assert fake.bound == {"temperature": 0.5, "max_tokens": 64}
    assert isinstance(fake.received[0], SystemMessage)
    assert isinstance(fake.received[1], HumanMessage)
    assert fake.received[1].content == "What is RAG?"


def test_builds_chat_openai_against_configured_endpoint():
    provider = HostedChatProvider(
        LLMConfig(api_model="m-1", api_base_url="https://example.test/v1/"), api_key="secret"
    )
    model = provider._model({})
    chat = getattr(model, "bound", model)
    assert type(chat).__name__ == "ChatOpenAI"
    assert chat.model_name == "m-1"
    assert str(chat.openai_api_base).rstrip("/") == "https://example.test/v1"


def test_error_returns_error_result_without_leaking_key():
    fake = FakeChatModel(error=RuntimeError("429 quota exceeded for key sk-very-secret"))
    result = HostedChatProvider(LLMConfig(), api_key="sk-very-secret", chat_model=fake).generate(MESSAGES)
    assert result.text == ""
    assert "quota exceeded" in result.error
    assert "sk-very-secret" not in result.error


def test_stream_yields_tokens():
    fake = FakeChatModel(chunks=["Hel", "", "lo"])
    tokens = list(HostedChatProvider(LLMConfig(), api_key="k", chat_model=fake).stream(MESSAGES))
    assert tokens == ["Hel", "lo"]


def test_missing_key_is_reported_not_raised(no_keys):
    result = HostedChatProvider(LLMConfig()).generate(MESSAGES)
    assert result.text == "" and "API key" in result.error


def test_auto_selects_hosted_when_key_set(monkeypatch, no_keys):
    monkeypatch.setattr("backend.llm.OllamaProvider.is_available", lambda self: False)
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert build_llm(LLMConfig(provider="auto")).name == "hosted"


def test_auto_skips_hosted_without_key(monkeypatch, no_keys):
    monkeypatch.setattr("backend.llm.OllamaProvider.is_available", lambda self: False)
    assert build_llm(LLMConfig(provider="auto")).name != "hosted"


# --------------------------------------------------------------------------- #
# ONNX cross-encoder
# --------------------------------------------------------------------------- #
class FakeEncoding:
    def __init__(self, n: int):
        self.ids = list(range(n))
        self.attention_mask = [1] * n
        self.type_ids = [0] * n


class FakeTokenizer:
    def encode_batch(self, pairs):
        return [FakeEncoding(4) for _ in pairs]


class FakeSession:
    """Scores a pair by its position: logits 0, 1, 2, ... in input order."""

    def __init__(self):
        self.calls = 0
        self.feeds = []

    def run(self, _outputs, feeds):
        self.feeds.append(feeds)
        n = feeds["input_ids"].shape[0]
        start = self.calls
        self.calls += n
        return [np.arange(start, start + n, dtype=np.float32).reshape(n, 1)]


def _scored(texts):
    return [ScoredChunk(chunk=Chunk(chunk_id=str(i), document_id="d", text=t))
            for i, t in enumerate(texts)]


def _fake_reranker(batch_size=2, with_type_ids=True):
    reranker = OnnxCrossEncoderReranker(RerankerConfig(batch_size=batch_size))
    reranker._session = FakeSession()
    reranker._tokenizer = FakeTokenizer()
    reranker._input_names = {"input_ids", "attention_mask"} | (
        {"token_type_ids"} if with_type_ids else set()
    )
    return reranker


def test_onnx_reranker_orders_by_logit_across_batches():
    reranker = _fake_reranker(batch_size=2)
    ranked = reranker.rerank("q", _scored(["a", "b", "c", "d", "e"]), top_n=3)
    # Logits rise with input order, so the last candidates rank first.
    assert [c.chunk.text for c in ranked] == ["e", "d", "c"]
    assert ranked[0].rerank_score == 4.0
    assert len(reranker._session.feeds) == 3  # 5 pairs in batches of 2


def test_onnx_reranker_feeds_token_type_ids_only_when_expected():
    with_types = _fake_reranker(with_type_ids=True)
    with_types.rerank("q", _scored(["a"]), top_n=1)
    assert "token_type_ids" in with_types._session.feeds[0]

    without = _fake_reranker(with_type_ids=False)
    without.rerank("q", _scored(["a"]), top_n=1)
    assert "token_type_ids" not in without._session.feeds[0]


def test_onnx_reranker_failure_keeps_fusion_order():
    reranker = _fake_reranker()
    reranker._session = None
    reranker._load = lambda: (_ for _ in ()).throw(RuntimeError("offline"))
    ranked = reranker.rerank("q", _scored(["a", "b", "c"]), top_n=2)
    assert [c.chunk.text for c in ranked] == ["a", "b"]


def test_build_reranker_prefers_onnx_over_mmr(monkeypatch):
    sentinel = _fake_reranker()
    monkeypatch.setattr(
        "backend.reranker.onnx_cross_encoder.load_onnx_cross_encoder",
        lambda name, batch_size=16: sentinel,
    )
    built = reranker_module.build_reranker(RerankerConfig(backend="onnx"), embedder=None)
    assert built is sentinel


def test_build_reranker_falls_back_to_mmr(monkeypatch):
    monkeypatch.setattr(
        "backend.reranker.onnx_cross_encoder.load_onnx_cross_encoder",
        lambda name, batch_size=16: None,
    )
    built = reranker_module.build_reranker(RerankerConfig(backend="onnx"), embedder=None)
    assert built.name == "mmr"


def test_mmr_backend_never_loads_models(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("should not load a cross-encoder")

    monkeypatch.setattr("backend.reranker.onnx_cross_encoder.load_onnx_cross_encoder", boom)
    monkeypatch.setattr(reranker_module, "_cross_encoder_available", boom)
    built = reranker_module.build_reranker(RerankerConfig(backend="mmr"), embedder=None)
    assert built.name == "mmr"


# --------------------------------------------------------------------------- #
# Mode-aware grounding
# --------------------------------------------------------------------------- #
def test_simplifying_modes_have_a_lower_grounding_bar():
    assert grounding_threshold("ELI5") < grounding_threshold("School") < GROUNDEDNESS_THRESHOLD
    assert grounding_threshold("Interview") == GROUNDEDNESS_THRESHOLD
    assert grounding_threshold(None) == GROUNDEDNESS_THRESHOLD
    assert grounding_threshold("no-such-mode") == GROUNDEDNESS_THRESHOLD


def test_good_eli5_answer_passes_its_bar_but_not_the_technical_one():
    context = _scored([
        "Hybrid retrieval combines dense vector search with sparse keyword search "
        "such as BM25, and fuses the two rankings."
    ])
    eli5 = ("Imagine looking for a toy two ways: by remembering what it looks like "
            "and by reading its name tag. Hybrid search does both, then combines "
            "the answers from keyword search and meaning search.")
    score = groundedness(eli5, context)
    assert grounding_threshold("ELI5") <= score < GROUNDEDNESS_THRESHOLD


# --------------------------------------------------------------------------- #
# Model auto-discovery
# --------------------------------------------------------------------------- #
from backend.llm.hosted import pick_chat_model  # noqa: E402


def test_pick_chat_model_prefers_newest_stable_flash():
    ids = [
        "models/gemini-2.5-flash", "models/gemini-3.6-flash", "models/gemini-3.8-flash",
        "models/gemini-3.8-flash-lite", "models/gemini-3.9-flash-preview-0412",
        "models/gemini-3.8-flash-image", "models/gemini-3.8-pro", "models/text-embedding-004",
        "models/gemini-3.8-flash-001",
    ]
    assert pick_chat_model(ids) == "gemini-3.8-flash"


def test_pick_chat_model_handles_no_match():
    assert pick_chat_model(["models/gemini-3.8-pro", "models/embedding-001"]) is None
    assert pick_chat_model([]) is None


def test_auto_model_is_resolved_from_the_endpoint(monkeypatch):
    monkeypatch.setattr(
        "backend.llm.hosted.list_models",
        lambda base, key, timeout=15.0: ["models/gemini-3.6-flash", "models/gemini-3.8-flash"],
    )
    provider = HostedChatProvider(LLMConfig(api_model="auto"), api_key="k")
    model = provider._model({})
    chat = getattr(model, "bound", model)
    assert provider.model == "gemini-3.8-flash"
    assert chat.model_name == "gemini-3.8-flash"


class StatusError(Exception):
    def __init__(self, status: int, message: str = "") -> None:
        super().__init__(f"Error code: {status} - {message}")
        self.status_code = status


def _provider_with_fake_models(monkeypatch, api_model: str, behaviour: dict,
                               prefer_lite: bool = False):
    """Provider whose per-model clients raise or answer per ``behaviour``."""
    monkeypatch.setattr(
        "backend.llm.hosted.list_models",
        lambda base, key, timeout=15.0: [
            "models/gemini-3.6-flash", "models/gemini-3.8-flash", "models/gemini-3.5-flash-lite",
        ],
    )
    built = []

    def build(self, model_id, timeout=None, max_tokens=None):
        built.append(model_id)
        outcome = behaviour.get(model_id, "ok")
        return FakeChatModel(error=outcome) if isinstance(outcome, Exception) \
            else FakeChatModel(reply=f"answer from {model_id}")

    monkeypatch.setattr(HostedChatProvider, "_build_chat_model", build)
    config = LLMConfig(api_model=api_model, api_prefer_lite=prefer_lite)
    return HostedChatProvider(config, api_key="k"), built


def test_rank_puts_lite_models_last():
    from backend.llm.hosted import rank_chat_models

    ranked = rank_chat_models(["models/gemini-3.5-flash-lite", "models/gemini-3.6-flash",
                               "models/gemini-3.8-flash", "models/gemini-3.8-flash-image"])
    assert ranked == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]


def test_overloaded_model_falls_back_to_next_and_sticks(monkeypatch):
    provider, built = _provider_with_fake_models(
        monkeypatch, "auto", {"gemini-3.8-flash": StatusError(503, "model is overloaded")}
    )
    first = provider.generate(MESSAGES)
    assert first.error is None and first.text == "answer from gemini-3.6-flash"
    assert provider.model == "gemini-3.6-flash"
    second = provider.generate(MESSAGES)
    assert second.text == "answer from gemini-3.6-flash"
    # Probes: 3.8 fails, 3.6 answers; then one client for 3.6, reused.
    assert built == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"]


def test_quota_errors_fall_through_to_lite(monkeypatch):
    provider, _ = _provider_with_fake_models(monkeypatch, "auto", {
        "gemini-3.8-flash": StatusError(429, "RESOURCE_EXHAUSTED"),
        "gemini-3.6-flash": StatusError(503, "unavailable"),
    })
    result = provider.generate(MESSAGES)
    assert result.text == "answer from gemini-3.5-flash-lite"


def test_retired_pinned_model_is_replaced(monkeypatch):
    provider, _ = _provider_with_fake_models(
        monkeypatch, "gemini-2.5-flash", {"gemini-2.5-flash": StatusError(404, "not found")}
    )
    result = provider.generate(MESSAGES)
    assert result.error is None and provider.model == "gemini-3.8-flash"


def test_auth_errors_do_not_trigger_fallback(monkeypatch):
    provider, built = _provider_with_fake_models(
        monkeypatch, "gemini-3.8-flash", {"gemini-3.8-flash": StatusError(401, "API key not valid")}
    )
    result = provider.generate(MESSAGES)
    assert result.text == "" and "401" in result.error
    assert built == ["gemini-3.8-flash"]


def test_probe_skips_listed_but_unservable_models(monkeypatch):
    provider, _ = _provider_with_fake_models(monkeypatch, "auto", {
        "gemini-3.8-flash": StatusError(503, "high demand"),
        "gemini-3.6-flash": TimeoutError("timed out"),
    })
    result = provider.generate(MESSAGES)
    assert provider.model == "gemini-3.5-flash-lite"
    assert result.text == "answer from gemini-3.5-flash-lite"


def test_non_chat_models_are_not_candidates():
    from backend.llm.hosted import rank_chat_models

    ids = ["models/gemini-omni-1.2-flash", "models/gemini-3.5-transcribe",
           "models/gemini-3.8-flash-tts", "models/gemini-3.8-live", "models/gemini-3.5-flash"]
    assert rank_chat_models(ids) == ["gemini-3.5-flash"]


def test_attempts_are_capped(monkeypatch):
    provider, built = _provider_with_fake_models(monkeypatch, "auto", {
        "gemini-3.8-flash": StatusError(503), "gemini-3.6-flash": StatusError(503),
        "gemini-3.5-flash-lite": StatusError(503),
    })
    provider.config.api_max_model_attempts = 2
    result = provider.generate(MESSAGES)
    # 3 probes (all fail), then 2 capped request attempts.
    assert result.text == "" and len(built) == 5


def test_warm_up_picks_model_without_raising(monkeypatch, no_keys):
    provider, _ = _provider_with_fake_models(monkeypatch, "auto", {
        "gemini-3.8-flash": StatusError(503, "high demand"),
    })
    assert provider.warm_up() == "gemini-3.6-flash"
    assert HostedChatProvider(LLMConfig()).warm_up() is None   # no key: no-op


def test_prefer_lite_tries_lite_models_first(monkeypatch):
    provider, built = _provider_with_fake_models(monkeypatch, "auto", {}, prefer_lite=True)
    assert provider.warm_up() == "gemini-3.5-flash-lite"
    assert built == ["gemini-3.5-flash-lite"]          # stopped at the first answer


def test_no_responsive_model_is_re_probed_later_not_stuck(monkeypatch):
    import backend.llm.hosted as hosted

    down = {m: StatusError(503) for m in
            ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash")}
    provider, _ = _provider_with_fake_models(monkeypatch, "auto", down, prefer_lite=True)
    provider.warm_up()
    assert provider._needs_probe is True               # nothing answered at startup

    down.clear()                                       # the service recovers
    clock = {"now": 1000.0}
    monkeypatch.setattr(hosted.time, "monotonic", lambda: clock["now"])
    provider._last_probe = 1000.0
    provider.config.api_reprobe_cooldown_s = 60.0
    clock["now"] = 1061.0                              # cooldown elapsed
    result = provider.generate(MESSAGES)
    assert result.error is None
    assert provider.model == "gemini-3.5-flash-lite" and provider._needs_probe is False
