"""Repository for persisting and querying agent runs, traces, and conversations."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from groundrag.db.models.agent import (
    AgentRun,
    AgentStep,
    CitationRecord,
    Conversation,
    Message,
    RetrievedPassage,
    ToolCall,
)
from groundrag.db.models.ingestion import Chunk, Document
from groundrag.errors import ConflictError, NotFoundError
from groundrag.schemas.agent import (
    AgentRunDetailResponse,
    AgentRunStatus,
    AgentRunTraceResponse,
    AgentStepDTO,
    AnswerPayload,
    ApprovalStatus,
    CitationTraceDTO,
    MessageRole,
    QueryClass,
    RetrievedPassageTraceDTO,
    ToolCallTraceDTO,
)
from groundrag.tools.base import DocLookupMatch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from groundrag.agent.state import PassageRecord, StepRecord, ToolCallRecord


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
        tool_calls: Sequence[ToolCallRecord] = (),
        pending_tool_call: ToolCallRecord | None = None,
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

    async def get_tool_call(self, tool_call_id: UUID) -> tuple[ToolCallTraceDTO, UUID] | None:
        """Fetch `(ToolCallTraceDTO, agent_run_id)` by `tool_call_id`."""
        ...

    async def record_approval_decision(
        self,
        tool_call_id: UUID,
        *,
        approved: bool,
        decided_by: str,
        decided_at: datetime,
    ) -> tuple[ToolCallTraceDTO, UUID]:
        """Atomically transition a PENDING tool call to APPROVED or REJECTED."""
        ...

    async def update_run_resumed(
        self,
        *,
        run_id: UUID,
        status: AgentRunStatus,
        answer: AnswerPayload,
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        new_steps: Sequence[StepRecord],
        citation_records: Sequence[dict[str, object]],
        updated_tool_call: ToolCallRecord | None = None,
    ) -> None:
        """Persist resumed execution state after tool approval/rejection."""
        ...

    async def get_daily_spend_usd(self, since: datetime) -> float:
        """Return total recorded `cost_usd` across agent runs created at or after `since`."""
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
        tool_calls: Sequence[ToolCallRecord] = (),
        pending_tool_call: ToolCallRecord | None = None,
        error: str | None = None,
    ) -> None:
        """Persist an agent run, steps, passages, citations, tool calls, and optional messages."""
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
            raw_chunk = rec.get("chunk_id")
            raw_tool = rec.get("tool_call_id")
            self._session.add(
                CitationRecord(
                    agent_run_id=run_id,
                    chunk_id=UUID(str(raw_chunk)) if raw_chunk is not None else None,
                    tool_call_id=UUID(str(raw_tool)) if raw_tool is not None else None,
                    ordinal=int(str(rec["ordinal"])),
                    quote=str(rec["quote"]),
                    claim_text=str(rec.get("claim_text", "")),
                    validated=bool(rec["validated"]),
                    validation_method=str(rec["validation_method"]),
                )
            )

        all_tool_records = list(tool_calls)
        if pending_tool_call is not None:
            all_tool_records.append(pending_tool_call)
        for tc in all_tool_records:
            self._session.add(
                ToolCall(
                    id=tc.id,
                    agent_run_id=run_id,
                    tool_name=tc.tool_name,
                    args=tc.args,
                    result=tc.result,
                    consequential=tc.consequential,
                    approval_status=tc.approval_status,
                    decided_by=tc.decided_by,
                    decided_at=datetime.now(tz=UTC) if tc.decided_by else None,
                    error=tc.error,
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
        """Fetch an agent run with ordered steps, passages, citations, and tool calls."""
        stmt = (
            select(AgentRun)
            .where(AgentRun.id == run_id)
            .options(
                selectinload(AgentRun.steps),
                selectinload(AgentRun.passages),
                selectinload(AgentRun.citations),
                selectinload(AgentRun.tool_calls),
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
                    tool_call_id=c.tool_call_id,
                    ordinal=c.ordinal,
                    quote=c.quote,
                    claim_text=c.claim_text,
                    validated=c.validated,
                    validation_method=c.validation_method,
                )
                for c in ordered_citations
            ),
            tool_calls=tuple(
                ToolCallTraceDTO(
                    id=tc.id,
                    tool_name=tc.tool_name,
                    args=dict(tc.args),
                    result=dict(tc.result) if tc.result is not None else None,
                    consequential=tc.consequential,
                    approval_status=tc.approval_status,
                    decided_by=tc.decided_by,
                    decided_at=tc.decided_at,
                    error=tc.error,
                )
                for tc in row.tool_calls
            ),
        )

    async def get_tool_call(self, tool_call_id: UUID) -> tuple[ToolCallTraceDTO, UUID] | None:
        """Fetch `(ToolCallTraceDTO, agent_run_id)` by `tool_call_id`."""
        row = await self._session.scalar(select(ToolCall).where(ToolCall.id == tool_call_id))
        if row is None:
            return None
        dto = ToolCallTraceDTO(
            id=row.id,
            tool_name=row.tool_name,
            args=dict(row.args),
            result=dict(row.result) if row.result is not None else None,
            consequential=row.consequential,
            approval_status=row.approval_status,
            decided_by=row.decided_by,
            decided_at=row.decided_at,
            error=row.error,
        )
        return dto, row.agent_run_id

    async def record_approval_decision(
        self,
        tool_call_id: UUID,
        *,
        approved: bool,
        decided_by: str,
        decided_at: datetime,
    ) -> tuple[ToolCallTraceDTO, UUID]:
        """Atomically transition a PENDING tool call to APPROVED or REJECTED."""
        row = await self._session.scalar(select(ToolCall).where(ToolCall.id == tool_call_id))
        if row is None:
            raise NotFoundError(f"Tool call '{tool_call_id}' not found.")
        if row.approval_status != ApprovalStatus.PENDING:
            raise ConflictError(
                f"Tool call '{tool_call_id}' is '{row.approval_status.value}', expected 'pending'."
            )
        row.approval_status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        row.decided_by = decided_by
        row.decided_at = decided_at
        await self._session.flush()
        dto = ToolCallTraceDTO(
            id=row.id,
            tool_name=row.tool_name,
            args=dict(row.args),
            result=dict(row.result) if row.result is not None else None,
            consequential=row.consequential,
            approval_status=row.approval_status,
            decided_by=row.decided_by,
            decided_at=row.decided_at,
            error=row.error,
        )
        return dto, row.agent_run_id

    async def update_run_resumed(
        self,
        *,
        run_id: UUID,
        status: AgentRunStatus,
        answer: AnswerPayload,
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        new_steps: Sequence[StepRecord],
        citation_records: Sequence[dict[str, object]],
        updated_tool_call: ToolCallRecord | None = None,
    ) -> None:
        """Persist resumed execution state after tool approval/rejection."""
        run = await self._session.scalar(select(AgentRun).where(AgentRun.id == run_id))
        if run is None:
            raise NotFoundError(f"Agent run '{run_id}' not found.")
        run.status = status
        run.answer = answer.model_dump(mode="json")
        run.latency_ms = latency_ms
        run.input_tokens = input_tokens
        run.output_tokens = output_tokens
        run.cost_usd = Decimal(str(round(cost_usd, 6)))

        if updated_tool_call is not None:
            tc_row = await self._session.scalar(
                select(ToolCall).where(ToolCall.id == updated_tool_call.id)
            )
            if tc_row is not None:
                tc_row.result = updated_tool_call.result
                tc_row.error = updated_tool_call.error

        for step in new_steps:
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

        for rec in citation_records:
            raw_chunk = rec.get("chunk_id")
            raw_tool = rec.get("tool_call_id")
            self._session.add(
                CitationRecord(
                    agent_run_id=run_id,
                    chunk_id=UUID(str(raw_chunk)) if raw_chunk is not None else None,
                    tool_call_id=UUID(str(raw_tool)) if raw_tool is not None else None,
                    ordinal=int(str(rec["ordinal"])),
                    quote=str(rec["quote"]),
                    claim_text=str(rec.get("claim_text", "")),
                    validated=bool(rec["validated"]),
                    validation_method=str(rec["validation_method"]),
                )
            )
        await self._session.flush()

    async def get_daily_spend_usd(self, since: datetime) -> float:
        """Return total recorded `cost_usd` across agent runs created at or after `since`."""
        stmt = select(func.coalesce(func.sum(AgentRun.cost_usd), 0)).where(
            AgentRun.created_at >= since
        )
        total = (await self._session.execute(stmt)).scalar_one()
        return float(total)


class PostgresDocLookupProvider:
    """Read-only `DocLookupProvider` querying `documents` and `chunks` in Postgres."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def lookup(
        self,
        *,
        document_title: str | None = None,
        section_prefix: str | None = None,
        limit: int = 3,
    ) -> Sequence[DocLookupMatch]:
        """Return matching document sections ordered by document and chunk index."""
        stmt = (
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.is_duplicate_of.is_(None))
        )
        if document_title is not None:
            stmt = stmt.where(Document.title.ilike(f"%{document_title}%"))
        stmt = stmt.order_by(Document.title, Chunk.chunk_index).limit(max(limit * 4, limit))
        rows = (await self._session.execute(stmt)).all()

        matches: list[DocLookupMatch] = []
        for chunk, doc in rows:
            if section_prefix is not None:
                joined = " > ".join(chunk.section_path).lower()
                if section_prefix.lower() not in joined:
                    continue
            matches.append(
                DocLookupMatch(
                    document_id=str(doc.id),
                    title=doc.title,
                    source_uri=doc.source_uri,
                    section_path=tuple(chunk.section_path),
                    snippet=chunk.text[:240],
                )
            )
            if len(matches) >= limit:
                break
        return matches
