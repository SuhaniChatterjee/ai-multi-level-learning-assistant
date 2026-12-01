"""Central configuration for the Concept Tutor RAG system.

Every tunable parameter in the pipeline lives here. Values resolve with the
precedence:

    explicit argument  >  environment variable  >  YAML file  >  dataclass default

The YAML file is optional (``config.yaml`` at the repo root by default), so the
system runs with zero configuration out of the box.

Design note
-----------
We deliberately use plain dataclasses rather than ``pydantic-settings`` so that
config has no dependency beyond the standard library. ``pydantic`` is available
in this project but config is imported by every module, including scripts that
should stay importable in a bare interpreter.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)

# Cache for resolved dataclass type hints (see ``_hints``).
_HINT_CACHE: dict[type, dict[str, Any]] = {}

# Repo root = two levels up from this file (backend/config/settings.py).
REPO_ROOT = Path(__file__).resolve().parents[2]

_TRUE = {"1", "true", "yes", "on", "y"}
_FALSE = {"0", "false", "no", "off", "n"}


# --------------------------------------------------------------------------- #
# Sub-configs
# --------------------------------------------------------------------------- #
@dataclass
class PathConfig:
    """Filesystem locations. All are created on demand."""

    data_dir: Path = REPO_ROOT / "data"
    store_dir: Path = REPO_ROOT / "data" / "store"
    upload_dir: Path = REPO_ROOT / "data" / "uploads"
    cache_dir: Path = REPO_ROOT / "data" / "cache"
    eval_dir: Path = REPO_ROOT / "data" / "eval"
    # Documents auto-ingested on first run when the index is empty, so a fresh
    # deployment has something to demonstrate immediately.
    seed_dir: Path = REPO_ROOT / "data" / "seed"

    def ensure(self) -> None:
        """Create every directory, tolerating read-only mounts.

        Managed hosts sometimes mount parts of the filesystem read-only; a
        directory we cannot create is not a reason to refuse to start.
        """
        for f in fields(self):
            try:
                getattr(self, f.name).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Could not create %s (%s)", getattr(self, f.name), exc)


@dataclass
class IngestionConfig:
    """Document loading and security limits."""

    # Security: hard ceiling on a single upload, enforced before any parsing.
    max_file_size_mb: float = 50.0
    # Security: total characters accepted from one document (anti-zip-bomb).
    max_document_chars: int = 5_000_000
    # Security: only these extensions are ever parsed.
    allowed_extensions: tuple[str, ...] = (
        ".pdf", ".txt", ".md", ".markdown", ".html", ".htm",
        ".docx", ".pptx", ".csv", ".tsv",
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff",
    )
    # Web fetching
    allow_web_urls: bool = True
    web_timeout_s: float = 20.0
    web_max_bytes: int = 10_000_000
    # OCR (requires the tesseract binary; skipped gracefully when absent)
    ocr_enabled: bool = True
    ocr_language: str = "eng"
    # Generate a short extractive summary per document at ingest time.
    summarize_on_ingest: bool = True


@dataclass
class ChunkingConfig:
    """Context-aware chunking parameters."""

    strategy: Literal["recursive", "markdown", "sentence", "semantic", "auto"] = "auto"
    chunk_size: int = 900          # characters
    chunk_overlap: int = 150       # characters
    min_chunk_chars: int = 80      # drop fragments smaller than this
    # Semantic chunking: split when cosine similarity between adjacent
    # sentence groups drops below this percentile of all observed drops.
    semantic_breakpoint_percentile: float = 90.0
    semantic_buffer_sentences: int = 1
    # Parent-child ("small-to-big") retrieval: children are embedded and
    # searched, parents are what the LLM actually reads.
    parent_child_enabled: bool = True
    parent_chunk_size: int = 2400


@dataclass
class EmbeddingConfig:
    """Embedding model selection and batching."""

    # Default is cached locally and works fully offline.
    # Swap to "BAAI/bge-small-en-v1.5" or "BAAI/bge-base-en-v1.5" when online.
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    # "auto" uses sentence-transformers when PyTorch is installed and falls back
    # to ONNX Runtime otherwise. The ONNX path runs the same MiniLM network in a
    # 17 MB runtime instead of torch's 427 MB wheel, which is what makes the app
    # installable on free container hosts.
    backend: Literal["auto", "sentence_transformers", "onnx"] = "auto"
    batch_size: int = 32
    normalize: bool = True
    device: str | None = None  # None -> auto-detect (cuda > mps > cpu)
    # BGE/E5 models expect an instruction prefix on the *query* side only.
    query_prefix: str = ""
    document_prefix: str = ""
    cache_embeddings: bool = True


@dataclass
class VectorStoreConfig:
    """Vector index backend."""

    # "numpy" needs no extra dependency and is the default.
    # FAISS (IndexFlatIP over L2-normalised vectors = exact cosine). Falls back
    # to the dependency-free NumPy store if faiss-cpu is not installed.
    backend: Literal["numpy", "faiss", "chroma"] = "faiss"
    collection: str = "concept_tutor"
    metric: Literal["cosine", "l2"] = "cosine"
    persist: bool = True


@dataclass
class RetrievalConfig:
    """Hybrid retrieval and fusion."""

    top_k: int = 20              # candidates from EACH retriever
    final_k: int = 5             # chunks handed to the LLM after reranking
    hybrid_enabled: bool = True
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    rrf_k: int = 60              # Reciprocal Rank Fusion smoothing constant
    # BM25 (Okapi) parameters
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # Drop fused candidates below this score before reranking.
    min_score: float = 0.0
    # Adaptive retrieval: skip retrieval entirely for chit-chat / meta queries.
    adaptive_enabled: bool = True


@dataclass
class RerankerConfig:
    """Cross-encoder reranking."""

    enabled: bool = True
    # "auto": PyTorch cross-encoder, else the ONNX export of the same model,
    # else MMR. "onnx" skips the PyTorch probe (used on the 1 GB deployment);
    # "torch" never tries ONNX; "mmr" forces the embedding-similarity fallback.
    backend: Literal["auto", "torch", "onnx", "mmr"] = "auto"
    # Falls back to embedding-similarity MMR when this model isn't available.
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = 5
    batch_size: int = 16
    # Maximal Marginal Relevance diversity factor used by the fallback reranker
    # and by post-rerank diversification. 1.0 = pure relevance, 0.0 = pure diversity.
    mmr_lambda: float = 0.7


@dataclass
class QueryTransformConfig:
    """Query rewriting / expansion / HyDE."""

    rewrite_enabled: bool = True       # history-aware standalone question
    expansion_enabled: bool = True     # lexical + LLM synonym expansion
    multi_query_enabled: bool = True
    multi_query_count: int = 3
    hyde_enabled: bool = False         # off by default: costly on small local LLMs
    self_query_enabled: bool = True    # extract metadata filters from the query
    max_query_chars: int = 2000


@dataclass
class CompressionConfig:
    """Contextual compression of retrieved chunks before prompting."""

    enabled: bool = True
    # Keep sentences whose similarity to the query exceeds this threshold.
    sentence_threshold: float = 0.25
    max_context_chars: int = 6000
    # Never compress a chunk below this fraction of its original length.
    min_keep_ratio: float = 0.25


@dataclass
class LLMConfig:
    """Language model provider and decoding parameters."""

    # "auto" probes: ollama daemon -> hosted API (if a key is set) -> local
    # transformers. "hosted" is any OpenAI-compatible chat API (Gemini default).
    # "extractive" skips generation entirely and answers from source sentences.
    # That needs no LLM in memory (~1 GB saved), which is what makes the system
    # fit a free 1 GB container. Answers stay grounded and cited, just not
    # paraphrased.
    provider: Literal[
        "auto", "transformers", "ollama", "hosted", "hf_endpoint", "extractive"
    ] = "auto"
    # Local transformers model (cached offline in this environment).
    model_name: str = "google/flan-t5-base"
    # Ollama model used when the daemon is reachable.
    ollama_model: str = "llama3.1:8b"
    ollama_host: str = "http://localhost:11434"
    # Hosted OpenAI-compatible chat API. Key: GEMINI_API_KEY or LLM_API_KEY.
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    # "auto" asks the endpoint which models this key can use and picks the
    # newest standard Flash model, so a retired model name cannot break the
    # app. Set an explicit id (e.g. "gemini-3.8-flash") to pin one.
    api_model: str = "auto"
    # Per-attempt timeout for the hosted API, and how many models to try when
    # one is overloaded / out of quota / retired before falling back to an
    # extractive answer.
    api_timeout_s: float = 20.0
    api_max_model_attempts: int = 3
    # With api_model="auto", probe up to this many models (best first) with a
    # tiny prompt and keep the first that answers within the probe timeout.
    api_max_probes: int = 12
    api_probe_timeout_s: float = 12.0
    # Try Flash-Lite before standard Flash. On the free tier the standard
    # models are frequently overloaded (503) or rate-limited (429) while Lite
    # answers in about a second; Lite's explanations were good at every level.
    api_prefer_lite: bool = True
    # After every model failed, wait this long before probing again.
    api_reprobe_cooldown_s: float = 60.0
    # HuggingFace Inference endpoint (opt-in; requires HUGGINGFACEHUB_API_TOKEN).
    hf_repo_id: str = "Qwen/Qwen2.5-72B-Instruct"
    temperature: float = 0.3
    max_new_tokens: int = 512
    top_p: float = 0.9
    # Upper bound only. The real limit is read from the model's tokenizer at
    # runtime and the smaller of the two wins (FLAN-T5 reports 512).
    context_window: int = 4096
    streaming: bool = True
    request_timeout_s: float = 120.0
    # When the generated answer is degenerate (a small model emitting two words,
    # looping, or echoing the question), fall back to an extractive answer built
    # from the retrieved sentences. Grounded and cited, just less fluent.
    extractive_fallback: bool = True


@dataclass
class MemoryConfig:
    """Conversation memory."""

    enabled: bool = True
    window_turns: int = 6            # keep last N user/assistant pairs verbatim
    summarize_older: bool = True     # roll older turns into a running summary
    max_summary_chars: int = 1200


@dataclass
class ObservabilityConfig:
    """Logging and tracing."""

    log_level: str = "INFO"
    json_logs: bool = False
    trace_enabled: bool = True
    # Persist per-request traces as JSONL for offline analysis.
    trace_file: Path | None = REPO_ROOT / "data" / "traces.jsonl"
    slow_stage_ms: float = 2000.0    # warn when a stage exceeds this


@dataclass
class SecurityConfig:
    """Input validation and prompt-injection defence."""

    sanitize_html: bool = True
    # Neutralise instruction-like text found *inside retrieved documents*.
    injection_defense: bool = True
    max_question_chars: int = 4000
    # Redact these patterns from context before prompting.
    redact_secrets: bool = True


@dataclass
class AppConfig:
    """Root configuration object."""

    paths: PathConfig = field(default_factory=PathConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    query_transform: QueryTransformConfig = field(default_factory=QueryTransformConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (``Path`` becomes ``str``)."""
        return json.loads(json.dumps(asdict(self), default=str))

    def summary(self) -> dict[str, Any]:
        """Compact view of the knobs that matter most, for /config and logs."""
        return {
            "embedding_model": self.embedding.model_name,
            "vector_backend": self.vector_store.backend,
            "llm_provider": self.llm.provider,
            "llm_model": self.llm.model_name,
            "chunk_size": self.chunking.chunk_size,
            "chunk_overlap": self.chunking.chunk_overlap,
            "chunk_strategy": self.chunking.strategy,
            "top_k": self.retrieval.top_k,
            "final_k": self.retrieval.final_k,
            "hybrid": self.retrieval.hybrid_enabled,
            "reranker": self.reranker.model_name if self.reranker.enabled else None,
            "temperature": self.llm.temperature,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _coerce(raw: Any, target: Any) -> Any:
    """Convert a raw YAML/env scalar to the annotated dataclass field type."""
    origin = get_origin(target)

    # Optional[X] / Union[...] -> use first non-None member.
    if origin is not None and type(None) in get_args(target):
        if raw is None or (isinstance(raw, str) and raw.lower() in {"none", "null", ""}):
            return None
        target = next(a for a in get_args(target) if a is not type(None))
        origin = get_origin(target)

    if origin is Literal:
        return raw
    if target is bool or isinstance(raw, bool) and target is bool:
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        raise ValueError(f"cannot parse boolean from {raw!r}")
    if target is int:
        return int(raw)
    if target is float:
        return float(raw)
    if target is Path:
        return Path(str(raw)).expanduser()
    if origin is tuple:
        if isinstance(raw, str):
            raw = [p.strip() for p in raw.split(",") if p.strip()]
        return tuple(raw)
    if target is str:
        return str(raw)
    return raw


def _hints(cls: type) -> dict[str, Any]:
    """Resolve real type objects for a dataclass.

    ``from __future__ import annotations`` turns every annotation into a string,
    so ``dataclasses.fields(...).type`` is unusable for coercion. ``get_type_hints``
    evaluates them back into types. Results are cached per class.
    """
    cached = _HINT_CACHE.get(cls)
    if cached is None:
        cached = get_type_hints(cls, globalns=globals())
        _HINT_CACHE[cls] = cached
    return cached


def _apply(obj: Any, data: dict[str, Any], prefix: str) -> None:
    """Recursively overlay ``data`` onto dataclass ``obj``."""
    by_name = {f.name: f for f in fields(obj)}
    hints = _hints(type(obj))
    for key, value in data.items():
        f = by_name.get(key)
        if f is None:
            logger.warning("Unknown config key ignored: %s%s", prefix, key)
            continue
        current = getattr(obj, f.name)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value, f"{prefix}{key}.")
            continue
        try:
            setattr(obj, f.name, _coerce(value, hints.get(f.name, str)))
        except (ValueError, TypeError) as exc:
            logger.warning("Bad config value for %s%s (%r): %s", prefix, key, value, exc)


def _apply_env(cfg: AppConfig, env: dict[str, str], prefix: str = "RAG_") -> None:
    """Overlay environment variables of the form ``RAG_<SECTION>__<FIELD>``.

    Example: ``RAG_RETRIEVAL__TOP_K=30``, ``RAG_LLM__PROVIDER=ollama``.
    """
    sections = {f.name.upper(): f.name for f in fields(cfg)}
    for raw_key, raw_val in env.items():
        if not raw_key.startswith(prefix) or "__" not in raw_key:
            continue
        section_key, _, field_key = raw_key[len(prefix):].partition("__")
        section = sections.get(section_key)
        if section is None:
            logger.warning("Unknown config section in env var %s", raw_key)
            continue
        _apply(getattr(cfg, section), {field_key.lower(): raw_val}, f"{section}.")


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
) -> AppConfig:
    """Build an :class:`AppConfig` from defaults, YAML, env vars and overrides."""
    cfg = AppConfig()

    path = Path(config_path) if config_path else REPO_ROOT / "config.yaml"
    if path.is_file():
        data = _read_structured(path)
        if data:
            _apply(cfg, data, "")
            logger.info("Loaded configuration from %s", path)

    _apply_env(cfg, dict(env if env is not None else os.environ))

    if overrides:
        _apply(cfg, overrides, "")

    cfg.paths.ensure()
    return cfg


def _read_structured(path: Path) -> dict[str, Any]:
    """Read YAML if PyYAML is present, else fall back to JSON."""
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError:
            logger.warning("PyYAML not installed; ignoring %s", path)
            return {}
        return yaml.safe_load(text) or {}
    return json.loads(text or "{}")


# Process-wide singleton, lazily built.
_CONFIG: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the shared :class:`AppConfig`, loading it on first use."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def set_config(cfg: AppConfig) -> None:
    """Replace the shared config (used by tests and the API ``/config`` route)."""
    global _CONFIG
    _CONFIG = cfg
