"""Retrieval-only evaluation runner with deterministic bootstrap CIs."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from groundrag.errors import ExternalServiceError
from groundrag.evaluation.answer_metrics import (
    compute_abstention_rates,
    evaluate_abstention,
    evaluate_correctness,
)
from groundrag.evaluation.citation_metrics import citation_coverage, citation_precision
from groundrag.evaluation.faithfulness import evaluate_faithfulness
from groundrag.evaluation.retrieval_metrics import (
    bootstrap_ci,
    compute_deduplicated_hits,
    compute_retrieval_hits,
    hit_rate_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k_spans,
    reciprocal_rank,
)
from groundrag.repositories.eval_repo import EvalRepository, build_summary
from groundrag.schemas.agent import AgentRunStatus, QueryOptions, QueryRequest
from groundrag.schemas.eval import (
    AnswerEvalMetrics,
    BootstrapCI,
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
    from uuid import UUID

    from groundrag.llm.base import LLMClient, LLMParams
    from groundrag.schemas.agent import AnswerPayload, RetrievedPassageTraceDTO
    from groundrag.schemas.eval import EvalQuestionRecord
    from groundrag.services.query_service import QueryService
    from groundrag.services.retrieval_service import RetrievalService


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def resolve_git_sha() -> str:
    """Return `GIT_SHA` env var, current HEAD commit SHA, or 'unknown' outside a git worktree."""
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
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
        run_id: UUID | None = None,
        dataset_id: UUID | None = None,
        qid_map: dict[str, UUID] | None = None,
    ) -> EvalRunSummary:
        """Run retrieval-only evaluation across all dataset questions and persist metrics."""
        started_at = self._clock()
        git_sha = self._git_sha_provider()
        if dataset_id is None or qid_map is None:
            dataset_id, qid_map = await self._repo.upsert_dataset(dataset)
        run_config: dict[str, object] = {
            **config.model_dump(mode="json"),
            "dataset_content_hash": dataset.content_hash,
        }
        if run_id is None:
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
            dedup_hits = compute_deduplicated_hits(
                chunk_spans,
                question.gold_evidence,
                threshold=config.overlap_threshold,
            )
            ndcg = ndcg_at_k(dedup_hits, len(question.gold_evidence), max_k)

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

    async def run_full_eval(
        self,
        dataset: LoadedEvalDataset,
        config: EvalExperimentConfig,
        *,
        query_service: QueryService,
        judge_llm: LLMClient,
        judge_params: LLMParams | None = None,
        collection_name: str | None = None,
        run_id: UUID | None = None,
        dataset_id: UUID | None = None,
        qid_map: dict[str, UUID] | None = None,
        is_fake_smoke: bool = False,
    ) -> EvalRunSummary:
        """Run full-pipeline agent + answer-quality evaluation."""
        started_at = self._clock()
        git_sha = self._git_sha_provider()
        if dataset_id is None or qid_map is None:
            dataset_id, qid_map = await self._repo.upsert_dataset(dataset)
        run_config: dict[str, object] = {
            **config.model_dump(mode="json"),
            "dataset_content_hash": dataset.content_hash,
            "mode": "pipeline_smoke_fake" if is_fake_smoke else "full_pipeline",
            "is_fake_smoke": is_fake_smoke,
        }
        if run_id is None:
            run_id = await self._repo.create_eval_run(
                dataset_id=dataset_id,
                experiment_name=config.experiment_name,
                config=run_config,
                git_sha=git_sha,
                started_at=started_at,
            )

        results: list[EvalResultRecord] = []
        max_k = max(config.k_values) if config.k_values else config.top_k

        for question in dataset.questions:
            try:
                payload = await query_service.query(
                    QueryRequest(
                        query=question.question,
                        filters=RetrievalFilters(corpus=[config.corpus]),
                        options=QueryOptions(
                            top_k=min(20, config.top_k),
                            mode=config.retrieval_mode,
                            rerank=config.rerank,
                            collection_name=collection_name,
                        ),
                    )
                )
            except (ExternalServiceError, TimeoutError) as exc:
                results.append(
                    self._build_infra_error_result(
                        question=question,
                        question_id=qid_map.get(question.qid),
                        config=config,
                        exc=exc,
                    )
                )
                continue
            trace = await query_service.get_run_trace(payload.run_id)
            (
                chunk_ids,
                hits,
                recalls,
                final_recalls,
                max_attempt,
                mrr,
                ndcg,
            ) = await self._score_trace_passages(
                trace.retrieved_passages,
                question=question,
                config=config,
                max_k=max_k,
            )

            abstained = payload.status != AgentRunStatus.ANSWERED
            abstain_reason_val = (
                payload.abstain_reason.value if payload.abstain_reason is not None else None
            )
            abstention_ok = evaluate_abstention(
                answerable=question.answerable,
                abstained=abstained,
            )

            if is_fake_smoke:
                faith_score: float | None = None
                faith_cost = 0.0
                cit_cov: float | None = None
                correct_bool: bool | None = None
                correct_cost = 0.0
                judge_rationale: str | None = "Skipped: fake smoke mode (not a quality benchmark)."
            else:
                (
                    faith_score,
                    faith_cost,
                    cit_cov,
                    correct_bool,
                    correct_cost,
                    judge_rationale,
                ) = await self._judge_question(
                    question=question,
                    payload=payload,
                    abstained=abstained,
                    judge_llm=judge_llm,
                    judge_params=judge_params,
                )
            cit_prec = citation_precision(trace.citations)
            total_cost = payload.usage.cost_usd + faith_cost + correct_cost

            results.append(
                EvalResultRecord(
                    qid=question.qid,
                    question_id=qid_map.get(question.qid),
                    agent_run_id=payload.run_id,
                    answerable=question.answerable,
                    category=question.category,
                    retrieved_chunk_ids=chunk_ids,
                    retrieval_hits=tuple(hits),
                    recall_at_k=recalls,
                    mrr=mrr,
                    ndcg=ndcg,
                    faithfulness=faith_score,
                    citation_precision=cit_prec,
                    citation_coverage=cit_cov,
                    answer_correct=correct_bool,
                    abstained=abstained,
                    abstention_correct=abstention_ok,
                    abstain_reason=abstain_reason_val,
                    retrieval_attempts=max_attempt,
                    final_recall_at_k=final_recalls,
                    latency_ms=payload.usage.latency_ms,
                    cost_usd=round(total_cost, 6),
                    judge_rationale=judge_rationale,
                )
            )

        answer_metrics = self._aggregate_answer_metrics(results, config)
        metrics = self._aggregate(results, config, answer_metrics=answer_metrics)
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

    async def _score_trace_passages(
        self,
        passages: Sequence[RetrievedPassageTraceDTO],
        *,
        question: EvalQuestionRecord,
        config: EvalExperimentConfig,
        max_k: int,
    ) -> tuple[
        tuple[UUID, ...],
        list[bool],
        dict[str, float],
        dict[str, float] | None,
        int,
        float,
        float,
    ]:
        """Compute attempt-1 and optional final-attempt retrieval metrics from trace passages."""
        max_attempt = max((p.attempt for p in passages), default=1)
        chunk_ids = tuple(p.chunk_id for p in passages if p.attempt == 1)
        final_attempt_chunks = (
            [p.chunk_id for p in passages if p.attempt == max_attempt] if max_attempt > 1 else []
        )
        all_needed_cids = tuple(dict.fromkeys([*chunk_ids, *final_attempt_chunks]))
        span_map = await self._repo.get_chunk_spans(all_needed_cids)
        chunk_spans = [span_map.get(cid, ("", 0, 0)) for cid in chunk_ids]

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
        final_recalls: dict[str, float] | None = None
        if max_attempt > 1:
            final_spans = [span_map.get(cid, ("", 0, 0)) for cid in final_attempt_chunks]
            final_recalls = {
                str(k): recall_at_k_spans(
                    final_spans,
                    question.gold_evidence,
                    k,
                    threshold=config.overlap_threshold,
                )
                for k in config.k_values
            }
        mrr = reciprocal_rank(hits)
        dedup_hits = compute_deduplicated_hits(
            chunk_spans,
            question.gold_evidence,
            threshold=config.overlap_threshold,
        )
        ndcg = ndcg_at_k(dedup_hits, len(question.gold_evidence), max_k)
        return chunk_ids, hits, recalls, final_recalls, max_attempt, mrr, ndcg

    def _build_infra_error_result(
        self,
        *,
        question: EvalQuestionRecord,
        question_id: UUID | None,
        config: EvalExperimentConfig,
        exc: Exception,
    ) -> EvalResultRecord:
        """Build an isolated infra-error row excluded from model quality metrics."""
        return EvalResultRecord(
            qid=question.qid,
            question_id=question_id,
            agent_run_id=None,
            answerable=question.answerable,
            category=question.category,
            retrieved_chunk_ids=(),
            retrieval_hits=(),
            recall_at_k={str(k): 0.0 for k in config.k_values},
            mrr=0.0,
            ndcg=0.0,
            abstained=False,
            abstention_correct=None,
            error_type=type(exc).__name__,
            latency_ms=0,
            cost_usd=0.0,
            judge_rationale=f"InfraError: {type(exc).__name__}: {exc}",
        )

    async def _judge_question(
        self,
        *,
        question: EvalQuestionRecord,
        payload: AnswerPayload,
        abstained: bool,
        judge_llm: LLMClient,
        judge_params: LLMParams | None,
    ) -> tuple[float | None, float, float | None, bool | None, float, str | None]:
        """Run faithfulness and correctness judges with per-call error isolation."""
        cited_cids = tuple(
            dict.fromkeys(c.chunk_id for c in payload.citations if c.chunk_id is not None)
        )
        chunk_texts = await self._repo.get_chunk_texts(cited_cids) if cited_cids else {}
        faith_score: float | None = None
        faith_cost = 0.0
        cit_cov: float | None = None
        error_notes: list[str] = []
        try:
            faith_report = await evaluate_faithfulness(
                payload,
                judge_llm,
                params=judge_params,
                chunk_texts=chunk_texts,
            )
            faith_score = faith_report.score
            faith_cost = faith_report.cost_usd
            cit_cov = (
                citation_coverage(
                    total_claims=faith_report.total_claims,
                    cited_claims=faith_report.cited_claims,
                )
                if not abstained
                else None
            )
        except (ExternalServiceError, TimeoutError) as exc:
            error_notes.append(f"FaithfulnessJudgeError: {type(exc).__name__}: {exc}")

        correct_res = None
        if not abstained and question.reference_answer:
            try:
                correct_res = await evaluate_correctness(
                    query=question.question,
                    answer_text=payload.answer,
                    reference_answer=question.reference_answer,
                    judge_llm=judge_llm,
                    params=judge_params,
                )
            except (ExternalServiceError, TimeoutError) as exc:
                error_notes.append(f"CorrectnessJudgeError: {type(exc).__name__}: {exc}")

        if error_notes:
            base_rat = correct_res.rationale if correct_res else ""
            judge_rationale: str | None = "; ".join(p for p in [base_rat, *error_notes] if p)
        else:
            judge_rationale = correct_res.rationale if correct_res else None
        return (
            faith_score,
            faith_cost,
            cit_cov,
            correct_res.correct if correct_res else None,
            correct_res.cost_usd if correct_res else 0.0,
            judge_rationale,
        )

    def _aggregate_answer_metrics(
        self,
        results: Sequence[EvalResultRecord],
        config: EvalExperimentConfig,
    ) -> AnswerEvalMetrics:
        def _opt_ci(values: list[float]) -> BootstrapCI | None:
            if not values:
                return None
            return bootstrap_ci(
                values,
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )

        faith_vals = [r.faithfulness for r in results if r.faithfulness is not None]
        prec_vals = [r.citation_precision for r in results if r.citation_precision is not None]
        cov_vals = [r.citation_coverage for r in results if r.citation_coverage is not None]
        corr_vals = [
            1.0 if r.answer_correct else 0.0 for r in results if r.answer_correct is not None
        ]
        non_error = [r for r in results if r.error_type is None]
        error_count = len(results) - len(non_error)
        unans_rate, false_abs_rate = compute_abstention_rates(
            [(r.answerable, r.abstained) for r in non_error]
        )
        total_cost = sum(r.cost_usd for r in results)
        return AnswerEvalMetrics(
            faithfulness=_opt_ci(faith_vals),
            citation_precision=_opt_ci(prec_vals),
            citation_coverage=_opt_ci(cov_vals),
            answer_correctness=_opt_ci(corr_vals),
            unanswerable_abstain_rate=unans_rate,
            false_abstain_rate=false_abs_rate,
            error_count=error_count,
            total_cost_usd=round(total_cost, 6),
            cost_per_query_usd=round(total_cost / len(results), 6) if results else 0.0,
        )

    def _aggregate(
        self,
        results: Sequence[EvalResultRecord],
        config: EvalExperimentConfig,
        *,
        answer_metrics: AnswerEvalMetrics | None = None,
    ) -> EvalAggregateMetrics:
        answerable = [r for r in results if r.answerable]
        unanswerable_count = len(results) - len(answerable)
        scored_answerable = [r for r in answerable if r.error_type is None]
        scored_results = [r for r in results if r.error_type is None]

        recall_cis = {
            str(k): bootstrap_ci(
                [r.recall_at_k.get(str(k), 0.0) for r in scored_answerable],
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )
            for k in config.k_values
        }
        hit_cis = {
            str(k): bootstrap_ci(
                [hit_rate_at_k(r.retrieval_hits, k) for r in scored_answerable],
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )
            for k in config.k_values
        }
        mrr_ci = bootstrap_ci(
            [r.mrr for r in scored_answerable],
            n_resamples=config.bootstrap_resamples,
            seed=config.seed,
        )
        max_k = max(config.k_values) if config.k_values else config.top_k
        ndcg_cis = {
            str(max_k): bootstrap_ci(
                [r.ndcg for r in scored_answerable],
                n_resamples=config.bootstrap_resamples,
                seed=config.seed,
            )
        }

        by_cat_groups: dict[str, list[EvalResultRecord]] = defaultdict(list)
        for r in scored_answerable:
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

        latencies = [float(r.latency_ms) for r in scored_results]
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
            answer_metrics=answer_metrics,
        )
