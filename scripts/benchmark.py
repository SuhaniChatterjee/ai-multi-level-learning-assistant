#!/usr/bin/env python3
"""Latency and scaling benchmark.

Measures the retrieval path at realistic corpus sizes so the reported numbers
mean something. Benchmarking an eight-chunk index tells you nothing — the
interesting question is how latency behaves as the index grows.

The synthetic corpus is built from real technical prose with varied topics and
identifiers, embedded with the real model, and searched through the real
pipeline (dense + BM25 + RRF + rerank). Nothing is mocked.

Examples::

    python scripts/benchmark.py                     # 1k, 5k, 20k chunks
    python scripts/benchmark.py --sizes 50000       # single large run
    python scripts/benchmark.py --no-rerank         # isolate retrieval cost
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import load_config  # noqa: E402
from backend.embeddings import build_embedder  # noqa: E402
from backend.reranker import build_reranker  # noqa: E402
from backend.retriever import HybridRetriever  # noqa: E402
from backend.utils.observability import setup_logging  # noqa: E402
from backend.utils.types import Chunk  # noqa: E402
from backend.vectorstore import build_vector_store  # noqa: E402

TOPICS = [
    ("backpropagation", "computes gradients of the loss with respect to each weight "
                        "by applying the chain rule backwards through the network"),
    ("gradient descent", "updates parameters in the direction opposite the gradient, "
                         "scaled by a learning rate that controls step size"),
    ("hybrid retrieval", "combines dense vector search with sparse BM25 keyword "
                         "matching and fuses the ranked lists with rank fusion"),
    ("cross-encoder reranking", "scores query and document jointly with full "
                                "attention, which is more accurate than a bi-encoder"),
    ("context-aware chunking", "respects section and sentence boundaries so that a "
                               "chunk never begins or ends in the middle of a thought"),
    ("prompt injection", "occurs when retrieved documents contain text that attempts "
                         "to override the model's instructions and must be neutralised"),
    ("photosynthesis", "converts light energy into chemical energy stored as glucose "
                       "inside the chloroplasts of plant cells"),
    ("cellular respiration", "breaks down glucose in the mitochondria to produce "
                             "adenosine triphosphate for cellular work"),
    ("distributed consensus", "requires a quorum of nodes to agree on an ordering of "
                              "operations despite network partitions and failures"),
    ("database indexing", "trades write throughput and storage for dramatically "
                          "faster lookups on the indexed columns"),
]

QUERIES = [
    "how are neural network weights updated during training",
    "why combine keyword search with semantic search",
    "what makes a cross encoder more accurate than a bi encoder",
    "how should documents be split before indexing",
    "how do plants convert sunlight into energy",
    "what happens when nodes disagree in a distributed system",
    "ERR-7734",                       # exact rare token: the BM25 path
    "what is the trade-off of adding a database index",
]


def build_corpus(size: int, seed: int = 1234) -> list[Chunk]:
    """Generate ``size`` varied chunks with realistic technical prose."""
    rng = random.Random(seed)
    chunks: list[Chunk] = []
    for i in range(size):
        topic, body = TOPICS[i % len(TOPICS)]
        # Vary surface form so chunks are not exact duplicates, and sprinkle in
        # unique identifiers so exact-match retrieval has something to find.
        filler = " ".join(
            rng.choice([
                "This behaviour is documented in the reference manual.",
                "Empirical results confirm the expected trade-off.",
                "The implementation detail matters at scale.",
                "Practitioners often overlook this subtlety.",
            ]) for _ in range(rng.randint(1, 3))
        )
        marker = f"ERR-{7000 + i}" if i % 500 == 0 else f"REF-{i:06d}"
        text = (f"Section {i % 97}: {topic.title()}. The {topic} mechanism {body}. "
                f"{filler} Reference identifier {marker}.")
        chunks.append(
            Chunk(
                chunk_id=f"chunk-{i:07d}",
                document_id=f"doc-{i // 200:04d}",
                text=text,
                filename=f"manual_{i // 200:03d}.pdf",
                page=(i % 200) + 1,
                heading=topic.title(),
                section=f"Manual > {topic.title()}",
                chunk_index=i,
            )
        )
    return chunks


def percentile(values: list[float], p: int) -> float:
    ordered = sorted(values)
    if len(ordered) < 2:
        return ordered[0] if ordered else 0.0
    return statistics.quantiles(ordered, n=100)[min(p, 99) - 1]


def run(size: int, tmp: Path, rerank: bool, repeats: int) -> dict:
    """Build an index of ``size`` chunks and measure query latency."""
    config = load_config(overrides={
        "paths": {"store_dir": str(tmp / f"s{size}"), "cache_dir": str(tmp / "c")},
        "embedding": {"cache_embeddings": False},
        "observability": {"trace_enabled": False},
    }, env={})

    embedder = build_embedder(config.embedding)
    store = build_vector_store(config.vector_store, config.paths.store_dir)
    store.clear()

    chunks = build_corpus(size)
    print(f"  embedding {size:,} chunks…", end="", flush=True)
    t0 = time.perf_counter()
    vectors = embedder.embed_documents([c.text for c in chunks])
    embed_s = time.perf_counter() - t0
    print(f" {embed_s:.1f}s ({size / embed_s:,.0f} chunks/s)")

    t0 = time.perf_counter()
    store.add(chunks, vectors)
    index_s = time.perf_counter() - t0

    retriever = HybridRetriever(store, embedder, config.retrieval)
    t0 = time.perf_counter()
    retriever.refresh()                       # builds the BM25 inverted index
    bm25_s = time.perf_counter() - t0

    reranker = build_reranker(config.reranker, embedder) if rerank else None

    # Warm up lazily-loaded models before timing.
    warm = retriever.retrieve(QUERIES[0], config.retrieval.top_k)
    if reranker:
        reranker.rerank(QUERIES[0], warm, config.reranker.top_n)

    retrieve_ms: list[float] = []
    total_ms: list[float] = []
    for _ in range(repeats):
        for query in QUERIES:
            t0 = time.perf_counter()
            candidates = retriever.retrieve(query, config.retrieval.top_k)
            r_ms = (time.perf_counter() - t0) * 1000
            retrieve_ms.append(r_ms)

            if reranker:
                t1 = time.perf_counter()
                reranker.rerank(query, candidates, config.reranker.top_n)
                total_ms.append(r_ms + (time.perf_counter() - t1) * 1000)
            else:
                total_ms.append(r_ms)

    store.clear()
    return {
        "size": size,
        "embed_s": embed_s,
        "index_s": index_s,
        "bm25_s": bm25_s,
        "retrieve_p50": statistics.median(retrieve_ms),
        "retrieve_p95": percentile(retrieve_ms, 95),
        "total_p50": statistics.median(total_ms),
        "total_p95": percentile(total_ms, 95),
        "n": len(retrieve_ms),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark retrieval latency vs corpus size.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 20000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true",
                        help="Measure retrieval only, without the cross-encoder.")
    args = parser.parse_args()

    setup_logging("ERROR")
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    rerank = not args.no_rerank
    print(f"Benchmark — hybrid retrieval (dense + BM25 + RRF)"
          f"{' + cross-encoder rerank' if rerank else ''}\n")

    rows = [run(size, tmp, rerank, args.repeats) for size in sorted(args.sizes)]

    print(f"\n{'chunks':>9} {'index build':>13} {'retrieve p50':>13} {'retrieve p95':>13} "
          f"{'end-to-end p50':>15} {'p95':>9}")
    print("-" * 78)
    for row in rows:
        build = row["index_s"] + row["bm25_s"]
        print(f"{row['size']:>9,} {build:>12.2f}s {row['retrieve_p50']:>12.1f}ms "
              f"{row['retrieve_p95']:>12.1f}ms {row['total_p50']:>14.1f}ms "
              f"{row['total_p95']:>8.1f}ms")
    print(f"\nqueries per configuration: {rows[0]['n']}  |  "
          f"retrieval = dense + BM25 + RRF fusion"
          f"{'; end-to-end adds cross-encoder reranking' if rerank else ''}")

    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
