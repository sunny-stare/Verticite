"""Repository for persisting and querying agent runs, traces, and conversations."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from groundrag.db.models.agent import (
    AgentRun,
    AgentStep,
    CitationRecord,
    Conversation,
    Message,
    RetrievedPassage,
)
from groundrag.errors import NotFoundError
from groundrag.schemas.agent import (
    AgentRunDetailResponse,
    AgentRunStatus,
    AgentRunTraceResponse,
    AgentStepDTO,
    AnswerPayload,
    CitationTraceDTO,
    MessageRole,
    QueryClass,
    RetrievedPassageTraceDTO,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from groundrag.agent.state import PassageRecord, StepRecord


class AgentRepository(Protocol):
    """Persistence contract for agent runs, traces, and conversations."""

    async def verify_conversation_exists(self, conversation_id: UUID) -> None:
        """Raise NotFoundError if `conversation_id` does not exist."""
        ...

    async def save_run_with_trace(
        self,
        *,
        run_id: UUID,
        conversation_id: UUID | None,
        query: str,
        query_class: QueryClass,
        status: AgentRunStatus,
        answer: AnswerPayload,
        retrieval_config: dict[str, object],
        agent_policy: dict[str, object],
        model: str,
        prompt_versions: dict[str, str],
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        git_sha: str,
        steps: Sequence[StepRecord],
        passages: Sequence[PassageRecord],
        citation_records: Sequence[dict[str, object]],
        error: str | None = None,
    ) -> None:
        """Persist an agent run and all associated trace records."""
        ...

    async def get_run(self, run_id: UUID) -> AgentRunDetailResponse | None:
        """Fetch a single agent run by id."""
        ...

    async def get_run_trace(self, run_id: UUID) -> AgentRunTraceResponse | None:
        """Fetch an agent run along with steps, retrieved passages, and citations."""
        ...


def _to_run_detail(row: AgentRun) -> AgentRunDetailResponse:
    return AgentRunDetailResponse(
        id=row.id,
        conversation_id=row.conversation_id,
        query=row.query,
        query_class=row.query_class,
        status=row.status,
        answer=AnswerPayload.model_validate(row.answer),
        retrieval_config=dict(row.retrieval_config),
        agent_policy=dict(row.agent_policy),
        model=row.model,
        prompt_versions=dict(row.prompt_versions),
        latency_ms=row.latency_ms,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cost_usd=float(row.cost_usd),
        trace_id=row.trace_id,
        error=row.error,
        git_sha=row.git_sha,
        created_at=row.created_at,
    )


class SqlAlchemyAgentRepository:
    """PostgreSQL-backed `AgentRepository` using SQLAlchemy 2.0 async."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def verify_conversation_exists(self, conversation_id: UUID) -> None:
        """Raise NotFoundError if `conversation_id` does not exist."""
        stmt = select(Conversation.id).where(Conversation.id == conversation_id)
        found = await self._session.scalar(stmt)
        if found is None:
            raise NotFoundError(f"Conversation '{conversation_id}' not found.")

    async def save_run_with_trace(
        self,
        *,
        run_id: UUID,
        conversation_id: UUID | None,
        query: str,
        query_class: QueryClass,
        status: AgentRunStatus,
        answer: AnswerPayload,
        retrieval_config: dict[str, object],
        agent_policy: dict[str, object],
        model: str,
        prompt_versions: dict[str, str],
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        git_sha: str,
        steps: Sequence[StepRecord],
        passages: Sequence[PassageRecord],
        citation_records: Sequence[dict[str, object]],
        error: str | None = None,
    ) -> None:
        """Persist an agent run, steps, passages, citations, and optional messages."""
        run = AgentRun(
            id=run_id,
            conversation_id=conversation_id,
            query=query,
            query_class=query_class,
            status=status,
            answer=answer.model_dump(mode="json"),
            retrieval_config=retrieval_config,
            agent_policy=agent_policy,
            model=model,
            prompt_versions=prompt_versions,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=Decimal(str(round(cost_usd, 6))),
            trace_id=str(run_id),
            error=error,
            git_sha=git_sha,
        )
        self._session.add(run)
        await self._session.flush()

        for step in steps:
            self._session.add(
                AgentStep(
                    agent_run_id=run_id,
                    ordinal=step.ordinal,
                    node=step.node,
                    input=step.input,
                    output=step.output,
                    latency_ms=step.latency_ms,
                    error=step.error,
                )
            )

        for passage in passages:
            self._session.add(
                RetrievedPassage(
                    agent_run_id=run_id,
                    chunk_id=passage.chunk_id,
                    rank=passage.rank,
                    score=passage.score,
                    stage=passage.stage,
                    attempt=passage.attempt,
                )
            )

        for rec in citation_records:
            self._session.add(
                CitationRecord(
                    agent_run_id=run_id,
                    chunk_id=UUID(str(rec["chunk_id"])),
                    ordinal=int(str(rec["ordinal"])),
                    quote=str(rec["quote"]),
                    claim_text=str(rec.get("claim_text", "")),
                    validated=bool(rec["validated"]),
                    validation_method=str(rec["validation_method"]),
                )
            )

        if conversation_id is not None:
            self._session.add(
                Message(
                    conversation_id=conversation_id,
                    role=MessageRole.USER,
                    content=query,
                    agent_run_id=run_id,
                )
            )
            self._session.add(
                Message(
                    conversation_id=conversation_id,
                    role=MessageRole.ASSISTANT,
                    content=answer.answer,
                    agent_run_id=run_id,
                )
            )
        await self._session.flush()

    async def get_run(self, run_id: UUID) -> AgentRunDetailResponse | None:
        """Fetch a single agent run by id."""
        stmt = select(AgentRun).where(AgentRun.id == run_id)
        row = await self._session.scalar(stmt)
        if row is None:
            return None
        return _to_run_detail(row)

    async def get_run_trace(self, run_id: UUID) -> AgentRunTraceResponse | None:
        """Fetch an agent run with ordered steps, retrieved passages, and citations."""
        stmt = (
            select(AgentRun)
            .where(AgentRun.id == run_id)
            .options(
                selectinload(AgentRun.steps),
                selectinload(AgentRun.passages),
                selectinload(AgentRun.citations),
            )
        )
        row = await self._session.scalar(stmt)
        if row is None:
            return None

        ordered_steps = sorted(row.steps, key=lambda s: s.ordinal)
        ordered_passages = sorted(row.passages, key=lambda p: (p.attempt, p.rank))
        ordered_citations = sorted(row.citations, key=lambda c: c.ordinal)

        return AgentRunTraceResponse(
            run=_to_run_detail(row),
            steps=tuple(
                AgentStepDTO(
                    ordinal=s.ordinal,
                    node=s.node,
                    input=dict(s.input),
                    output=dict(s.output),
                    latency_ms=s.latency_ms,
                    error=s.error,
                    created_at=s.created_at,
                )
                for s in ordered_steps
            ),
            retrieved_passages=tuple(
                RetrievedPassageTraceDTO(
                    chunk_id=p.chunk_id,
                    rank=p.rank,
                    score=p.score,
                    stage=p.stage,
                    attempt=p.attempt,
                )
                for p in ordered_passages
            ),
            citations=tuple(
                CitationTraceDTO(
                    chunk_id=c.chunk_id,
                    ordinal=c.ordinal,
                    quote=c.quote,
                    claim_text=c.claim_text,
                    validated=c.validated,
                    validation_method=c.validation_method,
                )
                for c in ordered_citations
            ),
        )
