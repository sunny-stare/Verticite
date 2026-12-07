"""Unit tests for M4 dataset loader, span-overlap relevance, metrics, and frozen 1.0.0 dataset."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from groundrag.errors import DomainValidationError, NotFoundError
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
from groundrag.schemas.eval import GoldEvidenceSpan


def test_chunk_matches_span_overlap_rule() -> None:
    span = GoldEvidenceSpan(
        doc_source_uri="corpus://pg/doc.md",
        char_start=100,
        char_end=200,
        quote="x" * 100,
    )
    # 50/100 = 0.50 of span -> relevant
    assert chunk_matches_span(
        chunk_source_uri="corpus://pg/doc.md",
        chunk_start=50,
        chunk_end=150,
        span=span,
    )
    # Small chunk (40 chars) inside span: 40/40 = 1.0 of chunk >= 0.5 -> relevant
    assert chunk_matches_span(
        chunk_source_uri="corpus://pg/doc.md",
        chunk_start=110,
        chunk_end=150,
        span=span,
    )
    # 20/100 = 0.20 of span and 20/100 = 0.20 of chunk -> not relevant
    assert not chunk_matches_span(
        chunk_source_uri="corpus://pg/doc.md",
        chunk_start=20,
        chunk_end=120,
        span=span,
    )
    # Wrong document -> not relevant
    assert not chunk_matches_span(
        chunk_source_uri="corpus://pg/other.md",
        chunk_start=100,
        chunk_end=200,
        span=span,
    )


def test_hand_computed_metrics_and_edge_cases() -> None:
    s1 = GoldEvidenceSpan(
        doc_source_uri="corpus://a",
        char_start=0,
        char_end=100,
        quote="a" * 100,
    )
    s2 = GoldEvidenceSpan(
        doc_source_uri="corpus://a",
        char_start=200,
        char_end=300,
        quote="b" * 100,
    )

    retrieved = [
        ("corpus://a", 500, 600),  # miss
        ("corpus://a", 0, 100),  # hit s1 (rank 2)
        ("corpus://a", 0, 100),  # hit s1 duplicate
        ("corpus://a", 200, 300),  # hit s2 (rank 4)
    ]
    hits = compute_retrieval_hits(retrieved, [s1, s2])
    assert hits == [False, True, True, True]

    assert recall_at_k_spans(retrieved, [s1, s2], k=1) == 0.0
    assert recall_at_k_spans(retrieved, [s1, s2], k=3) == 0.5
    assert recall_at_k_spans(retrieved, [s1, s2], k=10) == 1.0  # k > results edge case

    assert hit_rate_at_k(hits, 1) == 0.0
    assert hit_rate_at_k(hits, 2) == 1.0
    assert hit_rate_at_k([], 5) == 0.0

    assert reciprocal_rank(hits) == 0.5
    assert reciprocal_rank([False, False]) == 0.0

    # Hand-computed nDCG@4 for hits=[False, True, True, True], total_relevant=2:
    # DCG = 1/log2(3) + 1/log2(4) + 1/log2(5)
    # IDCG@4 with total_relevant=2 = 1/log2(2) + 1/log2(3)
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(
        ndcg_at_k(hits, total_relevant=2, k=4),
        expected_dcg / expected_idcg,
        rel_tol=1e-9,
    )

    # Edge cases: no gold evidence
    assert compute_retrieval_hits(retrieved, []) == [False, False, False, False]
    assert recall_at_k_spans(retrieved, [], k=5) == 0.0
    assert ndcg_at_k(hits, total_relevant=0, k=5) == 0.0


def test_bootstrap_ci_and_percentile_determinism() -> None:
    ci1 = bootstrap_ci([0.0, 0.5, 1.0, 1.0], n_resamples=200, seed=42)
    ci2 = bootstrap_ci([0.0, 0.5, 1.0, 1.0], n_resamples=200, seed=42)
    assert ci1 == ci2
    assert ci1.ci_low <= ci1.mean <= ci1.ci_high
    assert bootstrap_ci([]) == bootstrap_ci([])
    assert bootstrap_ci([0.75]).mean == 0.75

    assert percentile([], 95.0) == 0.0
    assert percentile([10.0], 95.0) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0


def test_frozen_pg16_dataset_and_experiment_configs_are_valid(tmp_path: Path) -> None:
    ds = load_eval_dataset(Path("eval/datasets/pg16-docs/1.0.0"), name="pg16-docs", version="1.0.0")
    validate_dataset_stats(ds, min_questions=50, min_unanswerable_ratio=0.15)
    assert len(ds.questions) == 55

    mini = load_eval_dataset(Path("tests/fixtures/eval_mini"), name="eval_mini", version="1.0.0")
    assert len(mini.questions) == 10

    smoke_cfg = load_experiment_config(Path("eval/experiments/smoke.yaml"))
    assert smoke_cfg.experiment_name == "smoke_eval_mini"
    base_cfg = load_experiment_config(Path("eval/experiments/dense_bge_small_400_50.yaml"))
    assert base_cfg.dense_model == "BAAI/bge-small-en-v1.5"

    with pytest.raises(NotFoundError):
        load_eval_dataset(tmp_path / "missing", name="x", version="1.0")
    with pytest.raises(DomainValidationError):
        validate_dataset_stats(mini, min_questions=50, min_unanswerable_ratio=0.15)
