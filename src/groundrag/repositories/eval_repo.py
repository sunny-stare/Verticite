"""Repository protocol and SQLAlchemy async implementation for evaluation runs."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Protocol

from sqlalchemy import select, update

from groundrag.db.models.eval import EvalDataset, EvalQuestion, EvalResult, EvalRun
from groundrag.db.models.ingestion import Chunk, Document
from groundrag.schemas.eval import (
    EvalAggregateMetrics,
    EvalResultRecord,
    EvalRunDetailResponse,
    EvalRunStatus,
    EvalRunSummary,
    LoadedEvalDataset,
    StoredEvalRunRow,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession


class EvalRepository(Protocol):
    """Persistence contract for evaluation datasets, runs, results, and chunk spans."""

    async def upsert_dataset(self, dataset: LoadedEvalDataset) -> tuple[UUID, dict[str, UUID]]:
        """Register dataset & questions idempotently; return `(dataset_id, {qid: uuid})`."""
        ...

    async def get_chunk_spans(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, tuple[str, int, int]]:
        """Return `{chunk_id: (doc_source_uri, char_start, char_end)}` from Postgres."""
        ...

    async def get_chunk_texts(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, str]:
        """Return `{chunk_id: text}` from Postgres."""
        ...

    async def create_eval_run(
        self,
        *,
        dataset_id: UUID,
        experiment_name: str,
        config: dict[str, object],
        git_sha: str,
        started_at: datetime,
    ) -> UUID:
        """Create an EvalRun row in RUNNING status."""
        ...

    async def save_eval_results(
        self,
        eval_run_id: UUID,
        results: Sequence[EvalResultRecord],
    ) -> None:
        """Persist per-question evaluation results."""
        ...

    async def complete_eval_run(
        self,
        eval_run_id: UUID,
        *,
        status: EvalRunStatus,
        metrics: EvalAggregateMetrics,
        finished_at: datetime,
    ) -> None:
        """Update EvalRun with aggregate metrics and terminal status."""
        ...

    async def fail_eval_run(self, eval_run_id: UUID, *, finished_at: datetime) -> None:
        """Mark an EvalRun as FAILED."""
        ...

    async def get_eval_run(self, eval_run_id: UUID) -> EvalRunDetailResponse | None:
        """Return a single eval run by ID paired with dataset metadata, or None."""
        ...

    async def list_completed_runs(
        self,
        *,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
    ) -> list[StoredEvalRunRow]:
        """Return completed eval runs paired with dataset metadata."""
        ...


class SqlAlchemyEvalRepository:
    """Async PostgreSQL implementation of `EvalRepository`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_dataset(self, dataset: LoadedEvalDataset) -> tuple[UUID, dict[str, UUID]]:
        """Register dataset & questions idempotently; return `(dataset_id, {qid: uuid})`."""
        stmt = select(EvalDataset).where(
            EvalDataset.name == dataset.name,
            EvalDataset.version == dataset.version,
        )
        ds_row = (await self._session.execute(stmt)).scalar_one_or_none()
        if ds_row is None:
            ds_row = EvalDataset(
                name=dataset.name,
                version=dataset.version,
                path=dataset.path,
                content_hash=dataset.content_hash,
                question_count=len(dataset.questions),
            )
            self._session.add(ds_row)
            await self._session.flush()

        q_stmt = select(EvalQuestion).where(EvalQuestion.dataset_id == ds_row.id)
        existing_questions = {
            q.qid: q.id for q in (await self._session.execute(q_stmt)).scalars().all()
        }
        qid_map: dict[str, UUID] = dict(existing_questions)

        for q in dataset.questions:
            if q.qid in qid_map:
                continue
            q_row = EvalQuestion(
                dataset_id=ds_row.id,
                qid=q.qid,
                question=q.question,
                answerable=q.answerable,
                reference_answer=q.reference_answer,
                category=q.category,
                difficulty=q.difficulty,
                gold_evidence=[span.model_dump(mode="json") for span in q.gold_evidence],
            )
            self._session.add(q_row)
            await self._session.flush()
            qid_map[q.qid] = q_row.id

        return ds_row.id, qid_map

    async def get_chunk_spans(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, tuple[str, int, int]]:
        """Return `{chunk_id: (doc_source_uri, char_start, char_end)}` from Postgres."""
        if not chunk_ids:
            return {}
        stmt = (
            select(Chunk.id, Document.source_uri, Chunk.char_start, Chunk.char_end)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id.in_(list(chunk_ids)))
        )
        rows = (await self._session.execute(stmt)).all()
        return {r[0]: (r[1], r[2], r[3]) for r in rows}

    async def get_chunk_texts(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, str]:
        """Return `{chunk_id: text}` from Postgres."""
        if not chunk_ids:
            return {}
        stmt = select(Chunk.id, Chunk.text).where(Chunk.id.in_(list(chunk_ids)))
        rows = (await self._session.execute(stmt)).all()
        return {r[0]: r[1] for r in rows}

    async def create_eval_run(
        self,
        *,
        dataset_id: UUID,
        experiment_name: str,
        config: dict[str, object],
        git_sha: str,
        started_at: datetime,
    ) -> UUID:
        """Create an EvalRun row in RUNNING status."""
        run = EvalRun(
            dataset_id=dataset_id,
            experiment_name=experiment_name,
            config=config,
            git_sha=git_sha,
            status=EvalRunStatus.RUNNING,
            metrics={},
            started_at=started_at,
        )
        self._session.add(run)
        await self._session.flush()
        return run.id

    async def save_eval_results(
        self,
        eval_run_id: UUID,
        results: Sequence[EvalResultRecord],
    ) -> None:
        """Persist per-question evaluation results."""
        for r in results:
            if r.question_id is None:
                continue
            self._session.add(
                EvalResult(
                    eval_run_id=eval_run_id,
                    question_id=r.question_id,
                    agent_run_id=r.agent_run_id,
                    retrieved_chunk_ids=list(r.retrieved_chunk_ids),
                    retrieval_hits=list(r.retrieval_hits),
                    recall_at_k=dict(r.recall_at_k),
                    mrr=r.mrr,
                    ndcg=r.ndcg,
                    faithfulness=r.faithfulness,
                    citation_precision=r.citation_precision,
                    citation_coverage=r.citation_coverage,
                    answer_correct=r.answer_correct,
                    abstained=r.abstained,
                    abstention_correct=r.abstention_correct,
                    latency_ms=r.latency_ms,
                    cost_usd=Decimal(str(r.cost_usd)),
                    judge_rationale=r.judge_rationale,
                )
            )
        await self._session.flush()

    async def complete_eval_run(
        self,
        eval_run_id: UUID,
        *,
        status: EvalRunStatus,
        metrics: EvalAggregateMetrics,
        finished_at: datetime,
    ) -> None:
        """Update EvalRun with aggregate metrics and terminal status."""
        stmt = (
            update(EvalRun)
            .where(EvalRun.id == eval_run_id)
            .values(
                status=status,
                metrics=metrics.model_dump(mode="json"),
                finished_at=finished_at,
            )
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def fail_eval_run(self, eval_run_id: UUID, *, finished_at: datetime) -> None:
        """Mark an EvalRun as FAILED."""
        stmt = (
            update(EvalRun)
            .where(EvalRun.id == eval_run_id)
            .values(status=EvalRunStatus.FAILED, finished_at=finished_at)
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def get_eval_run(self, eval_run_id: UUID) -> EvalRunDetailResponse | None:
        """Return a single eval run by ID paired with dataset metadata, or None."""
        stmt = (
            select(EvalRun, EvalDataset.name, EvalDataset.version)
            .join(EvalDataset, EvalRun.dataset_id == EvalDataset.id)
            .where(EvalRun.id == eval_run_id)
        )
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return None
        run, ds_name, ds_ver = row
        metrics = (
            EvalAggregateMetrics.model_validate(run.metrics)
            if run.status == EvalRunStatus.COMPLETED and run.metrics
            else None
        )
        return EvalRunDetailResponse(
            run_id=run.id,
            dataset_id=run.dataset_id,
            experiment_name=run.experiment_name,
            dataset_name=ds_name,
            dataset_version=ds_ver,
            git_sha=run.git_sha,
            status=run.status,
            config=dict(run.config),
            metrics=metrics,
            started_at=run.started_at,
            finished_at=run.finished_at,
        )

    async def list_completed_runs(
        self,
        *,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
    ) -> list[StoredEvalRunRow]:
        """Return completed eval runs ordered chronologically (oldest first)."""
        stmt = (
            select(EvalRun, EvalDataset.name, EvalDataset.version)
            .join(EvalDataset, EvalRun.dataset_id == EvalDataset.id)
            .where(EvalRun.status == EvalRunStatus.COMPLETED)
            .order_by(EvalRun.started_at.asc())
        )
        if dataset_name is not None:
            stmt = stmt.where(EvalDataset.name == dataset_name)
        if dataset_version is not None:
            stmt = stmt.where(EvalDataset.version == dataset_version)
        rows = (await self._session.execute(stmt)).all()
        return [
            StoredEvalRunRow(
                run_id=run.id,
                experiment_name=run.experiment_name,
                dataset_name=ds_name,
                dataset_version=ds_ver,
                git_sha=run.git_sha,
                config=dict(run.config),
                metrics=EvalAggregateMetrics.model_validate(run.metrics),
                started_at=run.started_at,
                finished_at=run.finished_at,
            )
            for run, ds_name, ds_ver in rows
        ]


def build_summary(
    *,
    run_id: UUID,
    dataset_id: UUID,
    experiment_name: str,
    dataset_name: str,
    dataset_version: str,
    git_sha: str,
    status: EvalRunStatus,
    config: dict[str, object] | None = None,
    metrics: EvalAggregateMetrics,
    results: Sequence[EvalResultRecord],
    started_at: datetime,
    finished_at: datetime | None,
) -> EvalRunSummary:
    """Assemble an immutable `EvalRunSummary`."""
    return EvalRunSummary(
        run_id=run_id,
        dataset_id=dataset_id,
        experiment_name=experiment_name,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        git_sha=git_sha,
        status=status,
        config=config or {},
        metrics=metrics,
        results=tuple(results),
        started_at=started_at,
        finished_at=finished_at,
    )
