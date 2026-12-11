"""Unit tests for extended evaluation comparison report and `build_report.py`."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from groundrag.evaluation.report import (
    render_answer_markdown_table,
    render_csv,
    render_markdown_table,
    row_from_stored_run,
)
from groundrag.schemas.eval import (
    AnswerEvalMetrics,
    BootstrapCI,
    EvalAggregateMetrics,
    StoredEvalRunRow,
)


def _sample_stored_run(*, with_answer: bool = True) -> StoredEvalRunRow:
    answer_metrics = (
        AnswerEvalMetrics(
            faithfulness=BootstrapCI(mean=0.92, ci_low=0.85, ci_high=0.98),
            citation_precision=BootstrapCI(mean=0.95, ci_low=0.88, ci_high=1.0),
            citation_coverage=BootstrapCI(mean=0.90, ci_low=0.82, ci_high=0.96),
            answer_correctness=BootstrapCI(mean=0.88, ci_low=0.79, ci_high=0.95),
            unanswerable_abstain_rate=0.9,
            false_abstain_rate=0.05,
            total_cost_usd=0.22,
            cost_per_query_usd=0.004,
        )
        if with_answer
        else None
    )
    return StoredEvalRunRow(
        run_id=uuid4(),
        experiment_name="agent_hybrid_bge_small_400_50",
        dataset_name="pg16-docs",
        dataset_version="1.0.0",
        git_sha="deadbee",
        config={
            "mode": "full_pipeline" if with_answer else "retrieval",
            "chunking": {
                "strategy": "heading_aware",
                "chunk_size_tokens": 400,
                "overlap_tokens": 50,
            },
            "dense_model": "BAAI/bge-small-en-v1.5",
            "sparse_model": "Qdrant/bm25",
            "retrieval_mode": "hybrid",
            "rerank": False,
            "top_k": 5,
        },
        metrics=EvalAggregateMetrics(
            question_count=55,
            answerable_count=45,
            unanswerable_count=10,
            recall_at_k={
                "1": BootstrapCI(mean=0.80, ci_low=0.70, ci_high=0.90),
                "3": BootstrapCI(mean=0.91, ci_low=0.84, ci_high=0.97),
                "5": BootstrapCI(mean=0.96, ci_low=0.90, ci_high=1.0),
            },
            hit_rate_at_k={
                "1": BootstrapCI(mean=0.80, ci_low=0.70, ci_high=0.90),
                "3": BootstrapCI(mean=0.91, ci_low=0.84, ci_high=0.97),
                "5": BootstrapCI(mean=0.96, ci_low=0.90, ci_high=1.0),
            },
            mrr=BootstrapCI(mean=0.87, ci_low=0.80, ci_high=0.93),
            ndcg_at_k={
                "5": BootstrapCI(mean=0.90, ci_low=0.84, ci_high=0.95),
            },
            latency_p50_ms=30.0,
            latency_p95_ms=45.0,
            answer_metrics=answer_metrics,
        ),
        started_at=datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
        finished_at=datetime(2026, 12, 11, 12, 1, tzinfo=UTC),
    )


def test_row_from_stored_run_includes_answer_metrics_and_cis() -> None:
    row = row_from_stored_run(_sample_stored_run(with_answer=True))
    assert row.mode == "full_pipeline"
    assert row.mrr_ci == "[0.800, 0.930]"
    assert row.faithfulness == 0.92
    assert row.faithfulness_ci == "[0.850, 0.980]"
    assert row.citation_precision == 0.95
    assert row.citation_coverage == 0.90
    assert row.answer_correctness == 0.88
    assert row.unanswerable_abstain_rate == 0.9
    assert row.false_abstain_rate == 0.05
    assert row.cost_per_query_usd == 0.004

    md = render_answer_markdown_table([row])
    assert "Faithfulness (95% CI)" in md
    assert "0.920 [0.850, 0.980]" in md
    assert "$0.0040" in md

    csv_text = render_csv([row])
    assert "faithfulness_ci" in csv_text
    assert "cost_per_query_usd" in csv_text


def test_render_answer_markdown_table_handles_retrieval_only_rows() -> None:
    row = row_from_stored_run(_sample_stored_run(with_answer=False))
    assert row.faithfulness is None
    ret_md = render_markdown_table([row])
    assert "agent_hybrid_bge_small_400_50" in ret_md
    ans_md = render_answer_markdown_table([row])
    assert "| - | - | - | - | - | - | 45.0 | - |" in ans_md
    assert Path("eval/experiments/agent_hybrid_bge_small_400_50.yaml").is_file()
