"""Shared pytest fixtures.

Most tests are deliberately model-free so the suite runs in seconds. Tests that
genuinely need the embedding model are marked ``slow`` and use a session-scoped
fixture, so the model loads at most once.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import AppConfig, load_config  # noqa: E402
from backend.utils.types import Chunk  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: requires loading a model")


@pytest.fixture
def tmp_config(tmp_path: Path) -> AppConfig:
    """Config with every path redirected into a temp directory."""
    return load_config(
        overrides={
            "paths": {
                "data_dir": str(tmp_path),
                "store_dir": str(tmp_path / "store"),
                "cache_dir": str(tmp_path / "cache"),
                "upload_dir": str(tmp_path / "uploads"),
                "eval_dir": str(tmp_path / "eval"),
                "seed_dir": str(tmp_path / "seed"),
            },
            "observability": {"trace_enabled": False},
        },
        env={},
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """A small, deterministic corpus used across retrieval tests."""
    texts = [
        ("Backpropagation computes gradients of the loss with respect to each "
         "weight by applying the chain rule backwards through the network."),
        ("Gradient descent updates parameters in the direction opposite to the "
         "gradient, scaled by the learning rate."),
        ("Photosynthesis converts light energy into chemical energy stored as "
         "glucose inside plant chloroplasts."),
        ("Error code E-4471 indicates a checksum mismatch in the transaction "
         "ledger and requires manual reconciliation."),
        ("The Adam optimizer maintains per-parameter adaptive learning rates "
         "using estimates of first and second moments."),
    ]
    return [
        Chunk(
            chunk_id=f"c{i}",
            document_id="doc1" if i < 3 else "doc2",
            text=text,
            filename="ml.pdf" if i < 3 else "ops.pdf",
            page=i + 1,
            heading=f"Section {i}",
            section=f"Guide > Section {i}",
            chunk_index=i,
        )
        for i, text in enumerate(texts)
    ]


class FakeEmbedder:
    """Deterministic hash-based embedder.

    Produces stable vectors without loading a model, so retrieval, compression
    and reranking logic can be tested quickly. Similarity is driven by shared
    tokens, which is enough to exercise the ranking code paths.
    """

    dimension = 64

    def _vector(self, text: str) -> list[float]:
        import hashlib

        vector = [0.0] * self.dimension
        for token in text.lower().split():
            digest = hashlib.md5(token.encode()).digest()
            for offset in range(4):
                index = digest[offset] % self.dimension
                vector[index] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(scope="session")
def real_embedder():
    """The actual embedding model. Session-scoped: loads at most once."""
    from backend.config.settings import EmbeddingConfig
    from backend.embeddings import build_embedder

    try:
        embedder = build_embedder(EmbeddingConfig(model_name="all-MiniLM-L6-v2"))
        _ = embedder.dimension
        return embedder
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Embedding model unavailable: {exc}")
