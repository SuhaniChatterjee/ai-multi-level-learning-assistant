"""Torch-free embeddings via ONNX Runtime.

Why this exists
---------------
``sentence-transformers`` pulls in PyTorch, whose Linux wheel is ~427 MB
unpacked to well over a gigabyte. That is the single largest cause of failed
installs on free container hosts — it exhausts the build's disk and time budget
before the app is ever started.

The same MiniLM model runs under ONNX Runtime with no PyTorch at all:

===========================  ==========  ============
component                    with torch  with ONNX
===========================  ==========  ============
runtime wheel                 427 MB      17 MB
model weights                 90 MB       23 MB (int8)
===========================  ==========  ============

Embedding quality is essentially unchanged — this is the exact same network,
exported rather than reimplemented. The int8-quantized variant costs a small
amount of accuracy for a 4x smaller download; set ``quantized=False`` to use
full precision.

The implementation reproduces what sentence-transformers does for MiniLM:
tokenize, run the encoder, mean-pool the token embeddings using the attention
mask, then L2-normalise.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from backend.config.settings import EmbeddingConfig
from backend.utils.observability import get_logger

logger = get_logger(__name__)

# Repos that publish ONNX exports. Checked in order.
_ONNX_SOURCES: dict[str, list[tuple[str, str]]] = {
    "sentence-transformers/all-MiniLM-L6-v2": [
        ("Xenova/all-MiniLM-L6-v2", "onnx/model_quantized.onnx"),
        ("sentence-transformers/all-MiniLM-L6-v2", "onnx/model.onnx"),
    ],
    "BAAI/bge-small-en-v1.5": [
        ("Xenova/bge-small-en-v1.5", "onnx/model_quantized.onnx"),
    ],
}
_DEFAULT_SOURCE = ("Xenova/all-MiniLM-L6-v2", "onnx/model_quantized.onnx")


def _normalise_model_name(name: str) -> str:
    """Accept bare model names as well as fully qualified repo ids."""
    if "/" in name:
        return name
    return f"sentence-transformers/{name}"


class OnnxEmbedder:
    """MiniLM-class sentence embeddings using ONNX Runtime.

    Satisfies the same :class:`~backend.embeddings.embedder.Embedder` protocol
    as the sentence-transformers backend, so it is a drop-in replacement.
    """

    def __init__(self, config: EmbeddingConfig | None = None,
                 cache_dir: Path | None = None, quantized: bool = True) -> None:
        self.config = config or EmbeddingConfig()
        self.model_name = _normalise_model_name(self.config.model_name)
        self.quantized = quantized
        self.max_length = 256          # MiniLM's trained context; longer is wasted
        self._session = None
        self._tokenizer = None
        self._dimension: int | None = None
        self._input_names: set[str] = set()
        self._lock = threading.Lock()

        from backend.embeddings.embedder import EmbeddingCache, _resolve_prefixes

        self.query_prefix, self.document_prefix = _resolve_prefixes(
            self.model_name, self.config
        )
        self._cache = (
            EmbeddingCache(cache_dir, f"onnx:{self.model_name}")
            if (self.config.cache_embeddings and cache_dir) else None
        )

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        """Download and open the ONNX model and tokenizer (once, thread-safe)."""
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            try:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "The ONNX embedding backend needs onnxruntime, tokenizers and "
                    "huggingface_hub. Install them, or use the sentence-transformers "
                    "backend instead."
                ) from exc

            candidates = _ONNX_SOURCES.get(self.model_name, [_DEFAULT_SOURCE])
            if not self.quantized:
                candidates = [(r, f.replace("_quantized", "")) for r, f in candidates]

            last_error: Exception | None = None
            for repo, filename in candidates:
                try:
                    logger.info("Loading ONNX embedder %s (%s)", repo, filename)
                    model_path = hf_hub_download(repo_id=repo, filename=filename)
                    tokenizer_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
                    break
                except Exception as exc:  # noqa: BLE001 - try the next source
                    logger.debug("ONNX source %s/%s unavailable: %s", repo, filename, exc)
                    last_error = exc
            else:
                raise RuntimeError(
                    f"No ONNX export available for {self.model_name}: {last_error}"
                )

            options = ort.SessionOptions()
            # Free hosts give one or two cores; oversubscribing hurts latency.
            options.intra_op_num_threads = 2
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                model_path, options, providers=["CPUExecutionProvider"]
            )
            self._input_names = {i.name for i in self._session.get_inputs()}

            self._tokenizer = Tokenizer.from_file(tokenizer_path)
            self._tokenizer.enable_truncation(max_length=self.max_length)
            self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

            # Output shape is (batch, tokens, hidden); hidden is the dimension.
            self._dimension = int(self._session.get_outputs()[0].shape[-1])
            logger.info("ONNX embedder ready (dim=%s, quantized=%s)",
                        self._dimension, self.quantized)

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load()
        return int(self._dimension or 384)

    # ------------------------------------------------------------------ #
    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Tokenize, run the encoder, mean-pool and normalise."""
        self._load()
        out: list[list[float]] = []
        batch = max(1, self.config.batch_size)

        for start in range(0, len(texts), batch):
            chunk = list(texts[start:start + batch])
            encodings = self._tokenizer.encode_batch(chunk)

            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            feeds = {"input_ids": input_ids, "attention_mask": attention}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array(
                    [e.type_ids for e in encodings], dtype=np.int64
                )
            feeds = {k: v for k, v in feeds.items() if k in self._input_names}

            hidden = self._session.run(None, feeds)[0]        # (b, t, h)

            # Masked mean pooling: padding tokens must not contribute.
            mask = attention[..., None].astype(np.float32)     # (b, t, 1)
            summed = (hidden * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), 1e-9, None)
            pooled = summed / counts

            if self.config.normalize:
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                pooled = pooled / np.clip(norms, 1e-9, None)

            out.extend(pooled.astype(np.float32).tolist())
        return out

    # ------------------------------------------------------------------ #
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages, consulting the on-disk cache first."""
        if not texts:
            return []
        prepared = [f"{self.document_prefix}{t}" for t in texts]
        results: list[list[float] | None] = [None] * len(prepared)
        pending: list[int] = []

        if self._cache is not None:
            for i, text in enumerate(prepared):
                hit = self._cache.get(text)
                if hit is None:
                    pending.append(i)
                else:
                    results[i] = hit
        else:
            pending = list(range(len(prepared)))

        if pending:
            vectors = self._encode([prepared[i] for i in pending])
            for i, vector in zip(pending, vectors):
                results[i] = vector
                if self._cache is not None:
                    self._cache.put(prepared[i], vector)
            if self._cache is not None:
                self._cache.flush()

        return [r for r in results if r is not None]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query, applying the query-side prefix."""
        return self._encode([f"{self.query_prefix}{text}"])[0]


def onnx_available() -> bool:
    """Whether the ONNX backend's dependencies are importable."""
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        from huggingface_hub import hf_hub_download  # noqa: F401

        return True
    except ImportError:
        return False
