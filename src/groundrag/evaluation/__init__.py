"""Evaluation harness components (dataset validation, retrieval metrics, runner)."""

from groundrag.evaluation.dataset import (
    load_eval_dataset,
    load_experiment_config,
    validate_dataset_stats,
)
from groundrag.evaluation.retrieval_metrics import (
    bootstrap_ci,
    chunk_matches_span,
    compute_retrieval_hits,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k_spans,
    reciprocal_rank,
)
from groundrag.evaluation.runner import EvalRunner

__all__ = [
    "EvalRunner",
    "bootstrap_ci",
    "chunk_matches_span",
    "compute_retrieval_hits",
    "hit_rate_at_k",
    "load_eval_dataset",
    "load_experiment_config",
    "ndcg_at_k",
    "percentile",
    "recall_at_k_spans",
    "reciprocal_rank",
    "validate_dataset_stats",
]
