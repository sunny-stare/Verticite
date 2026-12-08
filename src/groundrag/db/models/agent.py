"""PostgreSQL ORM models for M6 conversations, messages, agent runs, and traces."""

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Text,
    func,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from groundrag.db.base import Base
from groundrag.schemas.agent import AgentRunStatus, ApprovalStatus, MessageRole, QueryClass
from groundrag.schemas.retrieval import RetrievalStage


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _message_role_enum() -> SAEnum:
    return SAEnum(
        MessageRole,
        name="message_role",
        native_enum=True,
        values_callable=lambda obj: [item.value for item in obj],
    )


def _query_class_enum() -> SAEnum:
    return SAEnum(
        QueryClass,
        name="query_class",
        native_enum=True,
        values_callable=lambda obj: [item.value for item in obj],
    )


def _agent_status_enum() -> SAEnum:
    return SAEnum(
        AgentRunStatus,
        name="agent_run_status",
        native_enum=True,
        values_callable=lambda obj: [item.value for item in obj],
    )


def _retrieval_stage_enum() -> SAEnum:
    return SAEnum(
        RetrievalStage,
        name="retrieval_stage",
        native_enum=True,
        values_callable=lambda obj: [item.value for item in obj],
    )


def _approval_status_enum() -> SAEnum:
    return SAEnum(
        ApprovalStatus,
        name="approval_status",
        native_enum=True,
        values_callable=lambda obj: [item.value for item in obj],
    )


class Conversation(Base):
    """Multi-turn conversation container."""

    __tablename__ = "conversations"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        default=_utcnow,
    )
    metadata_: Mapped[dict[str, object]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )

    messages: Mapped[list["Message"]] = relationship(back_populates="conversation")


class Message(Base):
    """Single user or assistant turn in a conversation."""

    __tablename__ = "messages"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[MessageRole] = mapped_column(_message_role_enum(), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    agent_run_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        default=_utcnow,
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class AgentRun(Base):
    """Recorded execution of the LangGraph agent for a `/query` request."""

    __tablename__ = "agent_runs"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_class: Mapped[QueryClass] = mapped_column(_query_class_enum(), nullable=False)
    status: Mapped[AgentRunStatus] = mapped_column(_agent_status_enum(), nullable=False)
    answer: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    retrieval_config: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    agent_policy: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_versions: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False, default=dict)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6),
        nullable=False,
        default=Decimal("0"),
    )
    trace_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    git_sha: Mapped[str] = mapped_column(Text, nullable=False, default="unknown")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        default=_utcnow,
    )

    steps: Mapped[list["AgentStep"]] = relationship(back_populates="agent_run")
    passages: Mapped[list["RetrievedPassage"]] = relationship(back_populates="agent_run")
    citations: Mapped[list["CitationRecord"]] = relationship(back_populates="agent_run")
    tool_calls: Mapped[list["ToolCall"]] = relationship(back_populates="agent_run")


class AgentStep(Base):
    """Single node execution step inside an `AgentRun`."""

    __tablename__ = "agent_steps"
    __table_args__ = (Index("ix_agent_steps_run_ordinal", "agent_run_id", "ordinal"),)

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    agent_run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    node: Mapped[str] = mapped_column(Text, nullable=False)
    input: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    output: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        default=_utcnow,
    )

    agent_run: Mapped[AgentRun] = relationship(back_populates="steps")


class RetrievedPassage(Base):
    """Passage retrieved during an `AgentRun` (per retrieval attempt)."""

    __tablename__ = "retrieved_passages"
    __table_args__ = (Index("ix_retrieved_passages_run_id", "agent_run_id"),)

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    agent_run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    stage: Mapped[RetrievalStage] = mapped_column(_retrieval_stage_enum(), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    agent_run: Mapped[AgentRun] = relationship(back_populates="passages")


class CitationRecord(Base):
    """Validated or rejected citation persisted for an `AgentRun`."""

    __tablename__ = "citations"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    agent_run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=True,
    )
    tool_call_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("tool_calls.id", ondelete="CASCADE"),
        nullable=True,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    claim_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    validated: Mapped[bool] = mapped_column(Boolean, nullable=False)
    validation_method: Mapped[str] = mapped_column(Text, nullable=False)

    agent_run: Mapped[AgentRun] = relationship(back_populates="citations")


class ToolCall(Base):
    """Bounded tool invocation and approval gate record for an `AgentRun`."""

    __tablename__ = "tool_calls"
    __table_args__ = (Index("ix_tool_calls_run_id", "agent_run_id"),)

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    agent_run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    tool_name: Mapped[str] = mapped_column(Text, nullable=False)
    args: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    result: Mapped[dict[str, object] | None] = mapped_column(JSONB, nullable=True)
    consequential: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approval_status: Mapped[ApprovalStatus] = mapped_column(
        _approval_status_enum(),
        nullable=False,
        default=ApprovalStatus.NOT_REQUIRED,
    )
    decided_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    agent_run: Mapped[AgentRun] = relationship(back_populates="tool_calls")
