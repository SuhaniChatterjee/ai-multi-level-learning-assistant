#!/usr/bin/env python3
"""Evaluate retrieval and generation quality against a golden dataset.

Examples::

    python scripts/evaluate.py                          # retrieval only (fast)
    python scripts/evaluate.py --generate               # include generation metrics
    python scripts/evaluate.py --compare                # hybrid vs dense-only
    python scripts/evaluate.py --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.evaluation import Evaluator, format_report  # noqa: E402
from backend.pipelines.app import get_app  # noqa: E402
from backend.utils.observability import setup_logging  # noqa: E402

DEFAULT_DATASET = Path("data/eval/golden.json")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Golden dataset JSON.")
    parser.add_argument("--generate", action="store_true",
                        help="Also generate answers and score them (slower).")
    parser.add_argument("--compare", action="store_true",
                        help="Compare hybrid retrieval against dense-only.")
    parser.add_argument("--output", type=Path,
                        help="Write the full JSON report here.")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    setup_logging(args.log_level)

    if not args.dataset.is_file():
        print(f"Dataset not found: {args.dataset}")
        return 1

    app = get_app()
    if app.store.count() == 0:
        print("Nothing is indexed. Run: python scripts/ingest.py data/seed")
        return 1

    evaluator = Evaluator(app.pipeline, app.embedder)
    cases = evaluator.load_dataset(args.dataset)
    print(f"Evaluating {len(cases)} cases against {app.store.count()} chunks…\n")

    report = evaluator.evaluate(cases, generate=args.generate)
    print(format_report(report))

    if args.compare:
        print("\nAblation: hybrid vs dense-only\n" + "-" * 74)
        original = app.config.retrieval.hybrid_enabled
        rows = {}
        for label, enabled in (("hybrid (BM25+dense)", True), ("dense only", False)):
            app.config.retrieval.hybrid_enabled = enabled
            result = evaluator.evaluate(cases, generate=False)
            rows[label] = result["summary"]
        app.config.retrieval.hybrid_enabled = original

        keys = ["recall@5", "precision@5", "mrr", "ndcg@5", "hit_rate@5"]
        header = f"{'metric':<16}" + "".join(f"{label:>22}" for label in rows)
        print(header)
        print("-" * len(header))
        for key in keys:
            line = f"{key:<16}"
            for label in rows:
                line += f"{rows[label].get(key, 0):>22.4f}"
            print(line)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=str),
                               encoding="utf-8")
        print(f"\nFull report written to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
