#!/usr/bin/env python3
"""Ask a question from the command line.

Examples::

    python scripts/ask.py "Why combine BM25 with dense search?"
    python scripts/ask.py "What is chunk overlap?" --mode ELI5 --show-sources
    python scripts/ask.py "Explain reranking" --mode Interview --trace
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.pipelines.app import get_app  # noqa: E402
from backend.prompts.templates import MODES  # noqa: E402
from backend.utils.observability import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Query Concept Tutor.")
    parser.add_argument("question", help="The question to answer.")
    parser.add_argument("--mode", default="College", choices=list(MODES),
                        help="Explanation level.")
    parser.add_argument("--show-sources", action="store_true",
                        help="Print the retrieved chunks and their scores.")
    parser.add_argument("--trace", action="store_true",
                        help="Print per-stage latency.")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    setup_logging(args.log_level)
    app = get_app()

    if app.store.count() == 0:
        print("Nothing is indexed. Run: python scripts/ingest.py data/seed")
        return 1

    result = app.pipeline.answer(args.question, mode=args.mode)

    print(f"\n{'=' * 78}\nQ [{args.mode}]: {args.question}\n{'=' * 78}\n")
    print(result.answer)

    cited = [c for c in result.citations if c.marker]
    if cited:
        print("\nSources:")
        for citation in cited:
            location = citation.document
            if citation.page is not None:
                location += f", p.{citation.page}"
            if citation.section:
                location += f" § {citation.section}"
            print(f"  {citation.marker} {location}  (confidence {citation.confidence:.2f})")

    stats = result.trace.get("stats", {})
    print(f"\ngrounded={result.grounded}  groundedness={stats.get('groundedness')}")
    if stats.get("extractive_fallback"):
        print(f"note: generated answer rejected ({stats['extractive_fallback']}); "
              f"answered extractively from sources.")

    if args.show_sources:
        print(f"\n{'-' * 78}\nRetrieved chunks:")
        for index, scored in enumerate(result.contexts, start=1):
            chunk = scored.chunk
            print(f"\n[{index}] {chunk.filename} "
                  f"{f'p.{chunk.page} ' if chunk.page else ''}"
                  f"§ {chunk.section or '-'}")
            print(f"    confidence={scored.confidence:.3f} "
                  f"dense={scored.dense_score} bm25={scored.sparse_score} "
                  f"via={scored.retriever}")
            print(f"    {chunk.text[:220]}")

    if args.trace:
        print(f"\n{'-' * 78}\nPipeline trace ({result.trace.get('total_ms', 0):.0f} ms):")
        for stage in result.trace.get("stages", []):
            print(f"  {stage['name']:<24} {stage['ms']:>8.1f} ms")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
