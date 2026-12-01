"""Cross-encoder reranking on ONNX Runtime (no PyTorch).

The sentence-transformers ``CrossEncoder`` needs PyTorch, which does not fit the
free 1 GB deployment, so the cloud profile used to fall back to MMR reranking.
The same ``ms-marco-MiniLM-L-6-v2`` cross-encoder is published as an ONNX
export, which runs under the ONNX Runtime the embedder already loads: the
deployed app gets real joint query-document scoring for a ~23 MB model.

Inference mirrors ``CrossEncoder.predict``: tokenize each (query, passage) pair
as one sequence, run the encoder, read the single relevance logit.
"""

from __future__ import annotations

import functools
import threading
from typing import Sequence

import numpy as np

from backend.config.settings import RerankerConfig
from backend.utils.observability import get_logger
from backend.utils.types import ScoredChunk

logger = get_logger(__name__)

# Repos publishing ONNX exports of the cross-encoder, tried in order.
_ONNX_SOURCES: dict[str, list[tuple[str, str]]] = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": [
        ("Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model_quantized.onnx"),
        ("cross-encoder/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx"),
    ],
}


def _sources(model_name: str) -> list[tuple[str, str]]:
    return _ONNX_SOURCES.get(model_name, [(model_name, "onnx/model.onnx")])


class OnnxCrossEncoderReranker:
    """Joint query-document scoring with an ONNX cross-encoder."""

    name = "cross-encoder"

    def __init__(self, config: RerankerConfig | None = None, max_length: int = 512) -> None:
        self.config = config or RerankerConfig()
        self.max_length = max_length
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            last_error: Exception | None = None
            for repo, filename in _sources(self.config.model_name):
                try:
                    model_path = hf_hub_download(repo_id=repo, filename=filename)
                    tokenizer_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
                    break
                except Exception as exc:  # noqa: BLE001 - try the next source
                    last_error = exc
            else:
                raise RuntimeError(
                    f"No ONNX export available for {self.config.model_name}: {last_error}"
                )

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])

            tokenizer = Tokenizer.from_file(tokenizer_path)
            tokenizer.enable_truncation(max_length=self.max_length)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

            self._input_names = {i.name for i in session.get_inputs()}
            self._tokenizer = tokenizer
            self._session = session
            logger.info("ONNX cross-encoder ready (%s)", repo)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Relevance logits for each (query, passage) pair."""
        self._load()
        scores: list[float] = []
        batch = max(1, int(self.config.batch_size))
        for start in range(0, len(passages), batch):
            pairs = [(query, p) for p in passages[start:start + batch]]
            encodings = self._tokenizer.encode_batch(pairs)
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            logits = self._session.run(None, feeds)[0]
            scores.extend(np.asarray(logits, dtype=np.float32).reshape(len(pairs), -1)[:, 0].tolist())
        return np.asarray(scores, dtype=np.float32)

    def rerank(self, query: str, candidates: Sequence[ScoredChunk],
               top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        try:
            scores = self.score(query, [c.chunk.text for c in candidates])
        except Exception as exc:  # noqa: BLE001 - never fail the request
            logger.error("ONNX cross-encoder scoring failed (%s); keeping fusion order.", exc)
            return list(candidates)[:top_n]

        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
            candidate.score = float(score)
        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[:top_n]


@functools.lru_cache(maxsize=4)
def load_onnx_cross_encoder(model_name: str, batch_size: int = 16) -> OnnxCrossEncoderReranker | None:
    """A loaded ONNX cross-encoder, or ``None`` if it cannot be loaded.

    Cached so the model is downloaded and held in memory once per process.
    """
    try:
        reranker = OnnxCrossEncoderReranker(
            RerankerConfig(model_name=model_name, batch_size=batch_size)
        )
        reranker._load()
        return reranker
    except Exception as exc:  # noqa: BLE001 - offline, missing runtime, etc.
        logger.warning("ONNX cross-encoder '%s' unavailable (%s).", model_name, type(exc).__name__)
        return None
