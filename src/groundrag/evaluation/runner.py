"""Retrieval-only evaluation runner with deterministic bootstrap CIs."""

from __future__ import annotations

import shutil
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from groundrag.evaluation.retrieval_metrics import (
    bootstrap_ci,
    compute_retrieval_hits,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k_spans,
    reciprocal_rank,
)
from groundrag.repositories.eval_repo import EvalRepository, build_summary
from groundrag.schemas.eval import (
    EvalAggregateMetrics,
    EvalExperimentConfig,
    EvalResultRecord,
    EvalRunStatus,
    EvalRunSummary,
    LoadedEvalDataset,
)
from groundrag.schemas.retrieval import RetrievalFilters, RetrieveRequest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from groundrag.services.retrieval_service import RetrievalService


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def resolve_git_sha() -> str:
    """Return current HEAD commit SHA or 'unknown' outside a git worktree."""
    git_bin = shutil.which("git")
    if git_bin is None:
        return "unknown"
    try:
        out = subprocess.check_output(  # noqa: S603  # fixed resolved git binary
            [git_bin, "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


_DEFAULT_CATEGORY_K = 5


class EvalRunner:
    """Executes retrieval evaluation runs through the production `RetrievalService`."""

    def __init__(
        self,
        eval_repo: EvalRepository,
        retrieval_service: RetrievalService,
        *,
        clock: Callable[[], datetime] = _utcnow,
        git_sha_provider: Callable[[], str] = resolve_git_sha,
    ) -> None:
        self._repo = eval_repo
        self._retrieval = retrieval_service
        self._clock = clock
        self._git_sha_provider = git_sha_provider

    async def run_retrieval_eval(
        self,
        dataset: LoadedEvalDataset,
        config: EvalExperimentConfig,
        *,
        collection_name: str | None = None,
    ) -> EvalRunSummary:
        """Run retrieval-only evaluation across all dataset questions and persist metrics."""
        started_at = self._clock()
        git_sha = self._git_sha_provider()
        dataset_id, qid_map = await self._repo.upsert_dataset(dataset)
        run_config: dict[str, object] = {
            **config.model_dump(mode="json"),
            "dataset_content_hash": dataset.content_hash,
        }
        run_id = await self._repo.create_eval_run(
            dataset_id=dataset_id,
            experiment_name=config.experiment_name,
            config=run_config,
            git_sha=git_sha,
            started_at=started_at,
        )

        results: list[EvalResultRecord] = []
        max_k = max(config.k_values) if config.k_values else config.top_k
        effective_top_k = max(config.top_k, max_k)

        for question in dataset.questions:
            resp = await self._retrieval.retrieve(
                RetrieveRequest(
                    query=question.question,
                    top_k=effective_top_k,
                    k_prefetch=config.k_prefetch,
                    mode=config.retrieval_mode,
                    rerank=config.rerank,
                    filters=RetrievalFilters(corpus=[config.corpus]),
                    collection_name=collection_name,
                )
            )
            chunk_ids = tuple(c.chunk_id for c in resp.results)
            span_map = await self._repo.get_chunk_spans(chunk_ids)
            chunk_spans = [span_map.get(c.chunk_id, (c.source_uri, 0, 0)) for c in resp.results]

            hits = compute_retrieval_hits(
                chunk_spans,
                question.gold_evidence,
                threshold=config.overlap_threshold,
            )
            recalls = {
                str(k): recall_at_k_spans(
                    chunk_spans,
                    question.gold_evidence,
                    k,
                    threshold=config.overlap_threshold,
                )
                for k in config.k_values
            }
            mrr = reciprocal_rank(hits)
            ndcg = ndcg_at_k(hits, len(question.gold_evidence), max_k)

            results.append(
                EvalResultRecord(
                    qid=question.qid,
                    question_id=qid_map.get(question.qid),
                    answerable=question.answerable,
                    category=question.category,
                    retrieved_chunk_ids=chunk_ids,
                    retrieval_hits=tuple(hits),
                    recall_at_k=recalls,
                    mrr=mrr,
                    ndcg=ndcg,
                    latency_ms=resp.latency_ms,
                )
            )

        metrics = self._aggregate(results, config)
        finished_at = self._clock()
        await self._repo.save_eval_results(run_id, results)
        await self._repo.complete_eval_run(
            run_id,
            status=EvalRunStatus.COMPLETED,
            metrics=metrics,
            finished_at=finished_at,
        )
        return build_summary(
            run_id=run_id,
            dataset_id=dataset_id,
            experiment_name=config.experiment_name,
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            git_sha=git_sha,
            status=EvalRunStatus.COMPLETED,
            config=run_config,
            metrics=metrics,
            results=results,
            started_at=started_at,
            finished_at=finished_at,
        )

    def _aggregate(
        self,
        results: Sequence[EvalResultRecord],
        config: EvalExperimentConfig,
    ) -> EvalAggregateMetrics:
        answerable = [r for r in results if r.answerable]
        unanswerable_count = len(results) - len(answerable)

        recall_cis = {
            str(k): bootstrap_ci(
                [r.recall_at_k.get(str(k), 0.0) for r in answerable],
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )
            for k in config.k_values
        }
        hit_cis = {
            str(k): bootstrap_ci(
                [hit_rate_at_k(r.retrieval_hits, k) for r in answerable],
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )
            for k in config.k_values
        }
        mrr_ci = bootstrap_ci(
            [r.mrr for r in answerable],
            n_resamples=config.bootstrap_resamples,
            seed=config.seed,
        )
        max_k = max(config.k_values) if config.k_values else config.top_k
        ndcg_cis = {
            str(max_k): bootstrap_ci(
                [r.ndcg for r in answerable],
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )
        }

        by_cat_groups: dict[str, list[EvalResultRecord]] = defaultdict(list)
        for r in answerable:
            by_cat_groups[r.category].append(r)

        by_category: dict[str, dict[str, float]] = {}
        target_k = str(_DEFAULT_CATEGORY_K if _DEFAULT_CATEGORY_K in config.k_values else max_k)
        for cat, items in sorted(by_cat_groups.items()):
            by_category[cat] = {
                "count": float(len(items)),
                f"recall_at_{target_k}": sum(i.recall_at_k.get(target_k, 0.0) for i in items)
                / len(items),
                "mrr": sum(i.mrr for i in items) / len(items),
            }

        latencies = [float(r.latency_ms) for r in results]
        return EvalAggregateMetrics(
            question_count=len(results),
            answerable_count=len(answerable),
            unanswerable_count=unanswerable_count,
            recall_at_k=recall_cis,
            hit_rate_at_k=hit_cis,
            mrr=mrr_ci,
            ndcg_at_k=ndcg_cis,
            latency_p50_ms=percentile(latencies, 50.0),
            latency_p95_ms=percentile(latencies, 95.0),
            by_category=by_category,
        )
