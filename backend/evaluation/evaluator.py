"""Evaluation harness.

Runs a golden dataset through the pipeline and reports retrieval and generation
metrics. Two modes:

* **retrieval only** — fast, deterministic, no generation. This is what you run
  while tuning chunk size, ``top_k``, fusion weights or the reranker.
* **full** — also generates answers and scores faithfulness, relevancy and
  groundedness. Slower, because it runs the LLM once per question.

Golden dataset format (JSON list, or ``{"cases": [...]}``)::

    [
      {
        "question": "Why combine BM25 with dense search?",
        "relevant_keywords": ["hybrid", "reciprocal rank fusion"],
        "relevant_sections": ["Hybrid Retrieval"],
        "expected_answer": "optional reference answer"
      }
    ]

Relevance can be declared three ways, checked in this order: explicit
``relevant_chunk_ids``, ``relevant_sections`` (matched against chunk section
breadcrumbs), or ``relevant_keywords`` (matched against chunk text). Keywords
are the most practical, since chunk ids change whenever chunking parameters do —
which is exactly what you are trying to tune.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from backend.evaluation.metrics import (
    aggregate,
    answer_relevancy,
    average_precision,
    context_precision,
    faithfulness,
    groundedness_score,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from backend.utils.observability import get_logger
from backend.utils.types import Chunk, ScoredChunk

logger = get_logger(__name__)


@dataclass
class EvalCase:
    """One question plus its relevance declaration."""

    question: str
    relevant_chunk_ids: set[str] = field(default_factory=set)
    relevant_keywords: list[str] = field(default_factory=list)
    relevant_sections: list[str] = field(default_factory=list)
    expected_answer: str | None = None
    mode: str = "College"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        return cls(
            question=data["question"],
            relevant_chunk_ids=set(data.get("relevant_chunk_ids", [])),
            relevant_keywords=list(data.get("relevant_keywords", [])),
            relevant_sections=list(data.get("relevant_sections", [])),
            expected_answer=data.get("expected_answer"),
            mode=data.get("mode", "College"),
        )

    def resolve_relevant(self, all_chunks: Sequence[Chunk]) -> set[str]:
        """Determine which chunk ids count as relevant for this case."""
        if self.relevant_chunk_ids:
            return set(self.relevant_chunk_ids)

        relevant: set[str] = set()
        sections = [s.lower() for s in self.relevant_sections]
        keywords = [k.lower() for k in self.relevant_keywords]

        for chunk in all_chunks:
            section = (chunk.section or "").lower()
            if sections and any(s in section for s in sections):
                relevant.add(chunk.chunk_id)
                continue
            if keywords:
                text = chunk.text.lower()
                if all(k in text for k in keywords):
                    relevant.add(chunk.chunk_id)
        return relevant


@dataclass
class CaseResult:
    """Metrics for a single evaluation case."""

    question: str
    retrieved: list[str]
    relevant: list[str]
    metrics: dict[str, float]
    answer: str | None = None
    latency_ms: float = 0.0
    notes: str = ""


class Evaluator:
    """Scores the pipeline against a golden dataset."""

    def __init__(self, pipeline, embedder=None, k_values: Sequence[int] = (1, 3, 5, 10)):
        self.pipeline = pipeline
        self.embedder = embedder or getattr(pipeline, "embedder", None)
        self.k_values = tuple(sorted(k_values))

    # ------------------------------------------------------------------ #
    def load_dataset(self, path: str | Path) -> list[EvalCase]:
        """Read a golden dataset from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("cases", [])
        return [EvalCase.from_dict(item) for item in data]

    # ------------------------------------------------------------------ #
    def evaluate(self, cases: Sequence[EvalCase], generate: bool = False
                 ) -> dict[str, Any]:
        """Run every case and aggregate the metrics."""
        all_chunks = self.pipeline.store.get_all()
        if not all_chunks:
            raise RuntimeError("Nothing is indexed; ingest documents before evaluating.")

        results: list[CaseResult] = []
        for case in cases:
            results.append(self._run_case(case, all_chunks, generate))

        return {
            "summary": self._summarize(results, generate),
            "cases": [
                {
                    "question": r.question,
                    "metrics": r.metrics,
                    "retrieved": r.retrieved[:10],
                    "relevant": r.relevant,
                    "latency_ms": r.latency_ms,
                    **({"answer": r.answer} if r.answer else {}),
                    **({"notes": r.notes} if r.notes else {}),
                }
                for r in results
            ],
            "config": self.pipeline.config.summary(),
            "corpus": {"chunks": len(all_chunks)},
        }

    # ------------------------------------------------------------------ #
    def _run_case(self, case: EvalCase, all_chunks: Sequence[Chunk],
                  generate: bool) -> CaseResult:
        relevant = case.resolve_relevant(all_chunks)
        start = time.perf_counter()
        notes = ""

        if generate:
            answer_obj = self.pipeline.answer(case.question, mode=case.mode)
            contexts: list[ScoredChunk] = answer_obj.contexts
            answer_text = answer_obj.answer
        else:
            contexts, _ = self.pipeline.retrieve(case.question)
            answer_text = None

        latency = round((time.perf_counter() - start) * 1000, 1)
        retrieved = [c.chunk.chunk_id for c in contexts]

        if not relevant:
            notes = "no relevant chunks matched — check the case's keywords/sections"

        metrics: dict[str, float] = {}
        for k in self.k_values:
            metrics[f"precision@{k}"] = round(precision_at_k(retrieved, relevant, k), 4)
            metrics[f"recall@{k}"] = round(recall_at_k(retrieved, relevant, k), 4)
            metrics[f"hit_rate@{k}"] = round(hit_rate_at_k(retrieved, relevant, k), 4)
            metrics[f"ndcg@{k}"] = round(ndcg_at_k(retrieved, relevant, k), 4)
        metrics["mrr"] = round(reciprocal_rank(retrieved, relevant), 4)
        metrics["map"] = round(average_precision(retrieved, relevant), 4)

        context_texts = [c.chunk.context_text for c in contexts]
        metrics["context_precision"] = round(
            context_precision(context_texts, case.question, self.embedder), 4
        )

        if answer_text is not None:
            metrics["faithfulness"] = round(faithfulness(answer_text, context_texts), 4)
            metrics["answer_relevancy"] = round(
                answer_relevancy(answer_text, case.question, self.embedder), 4
            )
            metrics["groundedness"] = round(
                groundedness_score(answer_text, context_texts), 4
            )
            if case.expected_answer:
                metrics["answer_similarity"] = round(
                    answer_relevancy(answer_text, case.expected_answer, self.embedder), 4
                )

        return CaseResult(
            question=case.question,
            retrieved=retrieved,
            relevant=sorted(relevant),
            metrics=metrics,
            answer=answer_text,
            latency_ms=latency,
            notes=notes,
        )

    def _summarize(self, results: Sequence[CaseResult], generate: bool) -> dict[str, float]:
        """Average each metric across all cases."""
        if not results:
            return {}
        keys = {key for r in results for key in r.metrics}
        summary = {
            key: aggregate([r.metrics[key] for r in results if key in r.metrics])
            for key in sorted(keys)
        }
        summary["mean_latency_ms"] = aggregate([r.latency_ms for r in results])
        summary["cases"] = len(results)
        summary["cases_without_relevant"] = sum(1 for r in results if not r.relevant)
        return summary


def format_report(report: dict[str, Any]) -> str:
    """Render an evaluation report as readable text."""
    lines: list[str] = []
    summary = report["summary"]
    config = report.get("config", {})

    lines.append("=" * 74)
    lines.append("RETRIEVAL EVALUATION")
    lines.append("=" * 74)
    lines.append(f"corpus: {report['corpus']['chunks']} chunks | "
                 f"cases: {summary.get('cases', 0)}")
    lines.append(f"embed={config.get('embedding_model')} | "
                 f"chunk={config.get('chunk_size')}/{config.get('chunk_overlap')} | "
                 f"top_k={config.get('top_k')} final_k={config.get('final_k')} | "
                 f"hybrid={config.get('hybrid')}")
    if summary.get("cases_without_relevant"):
        lines.append(f"WARNING: {summary['cases_without_relevant']} case(s) matched no "
                     f"relevant chunks — their scores are meaningless.")
    lines.append("")

    retrieval_keys = [k for k in summary if "@" in k or k in {"mrr", "map"}]
    for key in sorted(retrieval_keys):
        lines.append(f"  {key:<22} {summary[key]:.4f}")

    generation_keys = [k for k in ("context_precision", "faithfulness",
                                   "answer_relevancy", "groundedness",
                                   "answer_similarity") if k in summary]
    if generation_keys:
        lines.append("")
        lines.append("GENERATION")
        for key in generation_keys:
            lines.append(f"  {key:<22} {summary[key]:.4f}")

    lines.append("")
    lines.append(f"  {'mean_latency_ms':<22} {summary.get('mean_latency_ms', 0):.1f}")
    lines.append("=" * 74)
    return "\n".join(lines)
