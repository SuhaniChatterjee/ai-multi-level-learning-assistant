"""Hosted LLM provider, ONNX cross-encoder reranking, and mode-aware grounding.

All model- and network-free: HTTP and ONNX sessions are faked.
"""

from __future__ import annotations

import json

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


class FakeResponse:
    def __init__(self, status: int, body=None, lines=None):
        self.status_code = status
        self._body = body
        self._lines = lines or []
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        return self._body

    def iter_lines(self, decode_unicode=False):
        yield from self._lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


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


def test_generate_parses_completion(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout, **kw):
        captured.update(url=url, headers=headers, payload=json)
        return FakeResponse(200, {
            "choices": [{"message": {"content": " RAG grounds answers. "}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        })

    monkeypatch.setattr("requests.post", fake_post)
    provider = HostedChatProvider(LLMConfig(api_model="m-1"), api_key="secret")
    result = provider.generate(MESSAGES, temperature=0.5, max_new_tokens=64)

    assert result.text == "RAG grounds answers."
    assert result.error is None and result.completion_tokens == 4
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["payload"]["model"] == "m-1"
    assert captured["payload"]["max_tokens"] == 64
    assert captured["payload"]["messages"][1] == {"role": "user", "content": "What is RAG?"}


def test_http_error_returns_error_result_without_leaking_key(monkeypatch):
    monkeypatch.setattr(
        "requests.post",
        lambda *a, **k: FakeResponse(429, {"error": {"message": "quota exceeded"}}),
    )
    result = HostedChatProvider(LLMConfig(), api_key="sk-very-secret").generate(MESSAGES)
    assert result.text == ""
    assert "429" in result.error and "quota exceeded" in result.error
    assert "sk-very-secret" not in result.error


def test_stream_parses_server_sent_events(monkeypatch):
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "Hel"}}]}),
        "",
        ": keep-alive",
        "data: " + json.dumps({"choices": [{"delta": {"content": "lo"}}]}),
        "data: [DONE]",
        "data: " + json.dumps({"choices": [{"delta": {"content": "ignored"}}]}),
    ]
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse(200, lines=lines))
    tokens = list(HostedChatProvider(LLMConfig(), api_key="k").stream(MESSAGES))
    assert tokens == ["Hel", "lo"]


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
