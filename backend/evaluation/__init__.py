"""Evaluation: retrieval and generation metrics, plus a dataset runner."""

from backend.evaluation.evaluator import (
    CaseResult,
    EvalCase,
    Evaluator,
    format_report,
)
from backend.evaluation.metrics import (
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

__all__ = [
    "CaseResult",
    "EvalCase",
    "Evaluator",
    "answer_relevancy",
    "average_precision",
    "context_precision",
    "faithfulness",
    "format_report",
    "groundedness_score",
    "hit_rate_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
