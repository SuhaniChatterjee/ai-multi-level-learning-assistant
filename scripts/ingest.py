#!/usr/bin/env python3
"""Index documents from the command line.

Examples::

    python scripts/ingest.py data/seed
    python scripts/ingest.py notes.pdf slides.pptx --stats
    python scripts/ingest.py https://en.wikipedia.org/wiki/Backpropagation
    python scripts/ingest.py --clear
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.pipelines.app import get_app  # noqa: E402
from backend.utils.observability import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index documents into Concept Tutor.")
    parser.add_argument("sources", nargs="*",
                        help="Files, directories or URLs to ingest.")
    parser.add_argument("--clear", action="store_true",
                        help="Empty the index before ingesting.")
    parser.add_argument("--stats", action="store_true",
                        help="Print index statistics when finished.")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Do not descend into subdirectories.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    app = get_app()

    if args.clear:
        app.store.clear()
        print("Index cleared.")

    if not args.sources and not args.clear:
        parser.error("Provide at least one source, or use --clear.")

    results = []
    for source in args.sources:
        path = Path(source)
        if source.startswith(("http://", "https://")):
            results.append(app.ingestion.ingest_url(source))
        elif path.is_dir():
            results.extend(app.ingestion.ingest_directory(path, not args.no_recursive))
        else:
            results.append(app.ingestion.ingest_file(path))

    if results:
        app.refresh()
        print()
        for result in results:
            if result.skipped:
                print(f"  =  {result.filename or result.source} (unchanged)")
            elif result.ok:
                pages = f", {result.pages} pages" if result.pages else ""
                print(f"  +  {result.filename or result.source}: "
                      f"{result.chunks} chunks{pages} ({result.duration_ms:.0f} ms)")
            else:
                print(f"  !  {result.source}: {result.error}")

        ok = sum(1 for r in results if r.ok)
        print(f"\n{ok}/{len(results)} succeeded, "
              f"{sum(r.chunks for r in results)} chunks indexed.")

    if args.stats:
        stats = app.ingestion.stats()
        print(f"\nIndex: {stats['documents']} documents, {stats['chunks']} chunks")
        print(f"Embedding model: {stats['embedding_model']}")
        print(f"Vector backend:  {stats['vector_backend']}")
        for doc in stats["detail"]:
            print(f"  - {doc['filename']}: {doc['chunks']} chunks")

    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
