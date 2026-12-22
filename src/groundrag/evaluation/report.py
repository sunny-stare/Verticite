"""Comparison report builder (Markdown and CSV) for retrieval/evaluation runs."""

from __future__ import annotations

import csv
import io
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.schemas.eval import BootstrapCI, EvalAggregateMetrics, StoredEvalRunRow


class EvalReportRow(BaseModel):
    """Flat tabular projection of one completed evaluation run."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    experiment_name: str
    dataset_version: str
    git_sha: str
    chunking: str
    dense_model: str
    sparse_model: str
    retrieval_mode: str
    rerank: bool
    top_k: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float | None = None
    mrr: float
    ndcg_at_5: float | None = None
    ndcg_at_10: float | None = None
    latency_p50_ms: float
    latency_p95_ms: float
    mode: str = "retrieval"
    mrr_ci: str | None = None
    faithfulness: float | None = None
    faithfulness_ci: str | None = None
    citation_precision: float | None = None
    citation_precision_ci: str | None = None
    citation_coverage: float | None = None
    citation_coverage_ci: str | None = None
    answer_correctness: float | None = None
    answer_correctness_ci: str | None = None
    unanswerable_abstain_rate: float | None = None
    false_abstain_rate: float | None = None
    cost_per_query_usd: float | None = None


def _metric_mean(
    metrics: EvalAggregateMetrics,
    bucket: str,
    key: str,
) -> float | None:
    mapping = getattr(metrics, bucket)
    ci = mapping.get(key)
    return float(ci.mean) if ci is not None else None


def _format_chunking(config: dict[str, object]) -> str:
    raw = config.get("chunking")
    if not isinstance(raw, dict):
        return "-"
    strategy = str(raw.get("strategy", "?"))
    size = raw.get("chunk_size_tokens", "?")
    overlap = raw.get("overlap_tokens", "?")
    return f"{strategy}({size}/{overlap})"


def _fmt_ci(ci: BootstrapCI | None) -> str | None:
    if ci is None:
        return None
    return f"[{ci.ci_low:.3f}, {ci.ci_high:.3f}]"


def row_from_stored_run(run: StoredEvalRunRow) -> EvalReportRow:
    """Convert a persisted `StoredEvalRunRow` into a flat report row."""
    cfg = run.config
    raw_top_k = cfg.get("top_k", 10)
    top_k = int(raw_top_k) if isinstance(raw_top_k, int | float) else 10
    sparse_val = cfg.get("sparse_model")
    sparse_model = str(sparse_val) if sparse_val else "-"
    ans = run.metrics.answer_metrics
    return EvalReportRow(
        run_id=str(run.run_id),
        experiment_name=run.experiment_name,
        dataset_version=run.dataset_version,
        git_sha=run.git_sha,
        chunking=_format_chunking(cfg),
        dense_model=str(cfg.get("dense_model", "-")),
        sparse_model=sparse_model,
        retrieval_mode=str(cfg.get("retrieval_mode", "dense")),
        rerank=bool(cfg.get("rerank", False)),
        top_k=top_k,
        recall_at_1=_metric_mean(run.metrics, "recall_at_k", "1") or 0.0,
        recall_at_3=_metric_mean(run.metrics, "recall_at_k", "3") or 0.0,
        recall_at_5=_metric_mean(run.metrics, "recall_at_k", "5") or 0.0,
        recall_at_10=_metric_mean(run.metrics, "recall_at_k", "10"),
        mrr=float(run.metrics.mrr.mean),
        ndcg_at_5=_metric_mean(run.metrics, "ndcg_at_k", "5"),
        ndcg_at_10=_metric_mean(run.metrics, "ndcg_at_k", "10"),
        latency_p50_ms=float(run.metrics.latency_p50_ms),
        latency_p95_ms=float(run.metrics.latency_p95_ms),
        mode=str(cfg.get("mode", "retrieval")),
        mrr_ci=_fmt_ci(run.metrics.mrr),
        faithfulness=float(ans.faithfulness.mean) if ans and ans.faithfulness else None,
        faithfulness_ci=_fmt_ci(ans.faithfulness) if ans else None,
        citation_precision=(
            float(ans.citation_precision.mean) if ans and ans.citation_precision else None
        ),
        citation_precision_ci=_fmt_ci(ans.citation_precision) if ans else None,
        citation_coverage=(
            float(ans.citation_coverage.mean) if ans and ans.citation_coverage else None
        ),
        citation_coverage_ci=_fmt_ci(ans.citation_coverage) if ans else None,
        answer_correctness=(
            float(ans.answer_correctness.mean) if ans and ans.answer_correctness else None
        ),
        answer_correctness_ci=_fmt_ci(ans.answer_correctness) if ans else None,
        unanswerable_abstain_rate=ans.unanswerable_abstain_rate if ans else None,
        false_abstain_rate=ans.false_abstain_rate if ans else None,
        cost_per_query_usd=ans.cost_per_query_usd if ans else None,
    )


def _fmt_opt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "-"


def render_markdown_table(rows: Sequence[EvalReportRow]) -> str:
    """Render evaluation comparison rows as a GitHub-flavored Markdown table."""
    header = (
        "| Experiment | Run ID | Git | Chunking | Dense | Sparse | Mode | Rerank | k | "
        "R@1 | R@3 | R@5 | R@10 | MRR | nDCG@k | p50 (ms) | p95 (ms) |"
    )
    sep = "|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row.experiment_name} | `{row.run_id[:8]}` | `{row.git_sha}` | "
            f"{row.chunking} | {row.dense_model} | {row.sparse_model} | {row.retrieval_mode} | "
            f"{'yes' if row.rerank else 'no'} | {row.top_k} | "
            f"{row.recall_at_1:.3f} | {row.recall_at_3:.3f} | {row.recall_at_5:.3f} | "
            f"{_fmt_opt(row.recall_at_10)} | {row.mrr:.3f} | "
            f"{_fmt_opt(row.ndcg_at_10 if row.ndcg_at_10 is not None else row.ndcg_at_5)} | "
            f"{row.latency_p50_ms:.1f} | {row.latency_p95_ms:.1f} |"
        )
    return "\n".join(lines) + "\n"


def _fmt_mean_ci(mean: float | None, ci: str | None) -> str:
    if mean is None:
        return "-"
    return f"{mean:.3f} {ci}" if ci else f"{mean:.3f}"


def render_answer_markdown_table(rows: Sequence[EvalReportRow]) -> str:
    """Render answer-quality, citation, abstention, latency, and cost comparison table."""
    header = (
        "| Experiment | Run ID | Git | Mode | Faithfulness (95% CI) | "
        "Cit. Prec (95% CI) | Cit. Cov (95% CI) | Correctness (95% CI) | "
        "Unans. Abstain | False Abstain | p95 (ms) | $/query |"
    )
    sep = "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        cost = f"${row.cost_per_query_usd:.4f}" if row.cost_per_query_usd is not None else "-"
        lines.append(
            f"| {row.experiment_name} | `{row.run_id[:8]}` | `{row.git_sha}` | {row.mode} | "
            f"{_fmt_mean_ci(row.faithfulness, row.faithfulness_ci)} | "
            f"{_fmt_mean_ci(row.citation_precision, row.citation_precision_ci)} | "
            f"{_fmt_mean_ci(row.citation_coverage, row.citation_coverage_ci)} | "
            f"{_fmt_mean_ci(row.answer_correctness, row.answer_correctness_ci)} | "
            f"{_fmt_opt(row.unanswerable_abstain_rate)} | "
            f"{_fmt_opt(row.false_abstain_rate)} | "
            f"{row.latency_p95_ms:.1f} | {cost} |"
        )
    return "\n".join(lines) + "\n"


def render_csv(rows: Sequence[EvalReportRow]) -> str:
    """Serialize evaluation comparison rows as CSV."""
    buf = io.StringIO()
    fields = list(EvalReportRow.model_fields.keys())
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row.model_dump())
    return buf.getvalue()
