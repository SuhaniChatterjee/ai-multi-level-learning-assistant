"""Embedding models.

Wraps sentence-transformers behind a small interface so the rest of the system
never imports it directly. Adds three production concerns the original code
lacked: batching, an on-disk cache, and asymmetric query/document prefixes.

**On prefixes.** BGE and E5 models are trained asymmetrically — queries need an
instruction prefix ("Represent this sentence for searching relevant passages: "
for BGE, "query: " for E5) while passages do not. Omitting it silently costs
several points of retrieval accuracy, so the correct prefixes are applied
automatically per model family unless overridden in config.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

from backend.config.settings import EmbeddingConfig
from backend.utils.observability import get_logger

logger = get_logger(__name__)

# Known asymmetric models -> (query_prefix, document_prefix).
_MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
    "e5": ("query: ", "passage: "),
    "gte": ("", ""),
    "nomic": ("search_query: ", "search_document: "),
    "instructor": ("Represent the question for retrieving supporting documents: ",
                   "Represent the document for retrieval: "),
}


@runtime_checkable
class Embedder(Protocol):
    """Structural interface every embedding backend satisfies."""

    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _resolve_prefixes(model_name: str, config: EmbeddingConfig) -> tuple[str, str]:
    """Pick query/document prefixes from config, falling back to model family."""
    if config.query_prefix or config.document_prefix:
        return config.query_prefix, config.document_prefix
    lowered = model_name.lower()
    for family, prefixes in _MODEL_PREFIXES.items():
        if family in lowered:
            return prefixes
    return "", ""


def _pick_device(requested: str | None) -> str:
    """Auto-detect the best available torch device."""
    if requested:
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class SentenceTransformerEmbedder:
    """Local embedding model via sentence-transformers.

    The model is loaded lazily on first use so that importing this module (for
    example in the API process at startup) stays cheap.
    """

    def __init__(self, config: EmbeddingConfig | None = None,
                 cache_dir: Path | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self.model_name = self.config.model_name
        self.query_prefix, self.document_prefix = _resolve_prefixes(self.model_name, self.config)
        self.device = _pick_device(self.config.device)
        self._model = None
        self._lock = threading.Lock()
        self._dimension: int | None = None
        self._cache = (
            EmbeddingCache(cache_dir, self.model_name)
            if (self.config.cache_embeddings and cache_dir) else None
        )

    # ------------------------------------------------------------------ #
    @property
    def model(self):
        """Lazily loaded sentence-transformers model (thread-safe)."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:  # pragma: no cover
                        raise RuntimeError(
                            "sentence-transformers is required for embeddings."
                        ) from exc
                    logger.info("Loading embedding model %s on %s",
                                self.model_name, self.device)
                    self._model = SentenceTransformer(self.model_name, device=self.device)
                    self._dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    @property
    def dimension(self) -> int:
        """Embedding width. Loads the model if it has not been loaded yet."""
        if self._dimension is None:
            _ = self.model
        return int(self._dimension or 0)

    # ------------------------------------------------------------------ #
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages in batches, consulting the cache first."""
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

        logger.debug("Embedded %d texts (%d cached)", len(texts), len(texts) - len(pending))
        return [r for r in results if r is not None]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query, applying the query-side prefix."""
        return self._encode([f"{self.query_prefix}{text}"])[0]

    # ------------------------------------------------------------------ #
    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [v.astype("float32").tolist() for v in vectors]


class EmbeddingCache:
    """Content-addressed on-disk embedding cache.

    Keyed by ``sha256(model_name + text)``, so changing the embedding model
    never returns stale vectors. Kept as a single JSONL file that is appended to
    and loaded once — adequate for the document volumes this system targets and
    free of any database dependency.
    """

    def __init__(self, cache_dir: Path, model_name: str) -> None:
        self.path = Path(cache_dir) / f"emb_{_slug(model_name)}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._model_name = model_name
        self._store: dict[str, list[float]] = {}
        self._buffer: list[tuple[str, list[float]]] = []
        self._load()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model_name}\x1f{text}".encode()).hexdigest()[:32]

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        self._store[record["k"]] = record["v"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # tolerate a partially written trailing line
            logger.debug("Loaded %d cached embeddings", len(self._store))
        except OSError as exc:
            logger.warning("Could not read embedding cache: %s", exc)

    def get(self, text: str) -> list[float] | None:
        return self._store.get(self._key(text))

    def put(self, text: str, vector: list[float]) -> None:
        key = self._key(text)
        if key not in self._store:
            self._store[key] = vector
            self._buffer.append((key, vector))

    def flush(self) -> None:
        """Append buffered entries to disk. Failures are non-fatal."""
        if not self._buffer:
            return
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                for key, vector in self._buffer:
                    fh.write(json.dumps({"k": key, "v": vector}) + "\n")
        except OSError as exc:
            logger.warning("Could not persist embedding cache: %s", exc)
        finally:
            self._buffer.clear()


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)[:60]


def build_embedder(config: EmbeddingConfig | None = None,
                   cache_dir: Path | None = None) -> Embedder:
    """Build the configured embedding backend.

    ``backend="auto"`` prefers sentence-transformers when PyTorch is installed
    and falls back to ONNX Runtime otherwise. That fallback is what allows the
    app to deploy to hosts where torch's 427 MB wheel cannot be installed —
    the ONNX path runs the same MiniLM network in ~17 MB of runtime.
    """
    config = config or EmbeddingConfig()
    backend = getattr(config, "backend", "auto")

    if backend == "onnx":
        from backend.embeddings.onnx_embedder import OnnxEmbedder

        return OnnxEmbedder(config=config, cache_dir=cache_dir)

    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(config=config, cache_dir=cache_dir)

    # auto
    try:
        import torch  # noqa: F401
        import sentence_transformers  # noqa: F401

        return SentenceTransformerEmbedder(config=config, cache_dir=cache_dir)
    except ImportError:
        from backend.embeddings.onnx_embedder import OnnxEmbedder, onnx_available

        if onnx_available():
            logger.info("PyTorch unavailable; using the ONNX embedding backend.")
            return OnnxEmbedder(config=config, cache_dir=cache_dir)
        raise RuntimeError(
            "No embedding backend available. Install either "
            "'sentence-transformers' (requires torch) or "
            "'onnxruntime tokenizers huggingface_hub'."
        ) from None
