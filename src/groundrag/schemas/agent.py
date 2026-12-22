"""Pydantic schemas for the LangGraph agent, `/query`, `/runs`, and structured LLM outputs."""

import re
from datetime import datetime
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from groundrag.schemas.retrieval import RetrievalFilters, RetrievalMode, RetrievalStage

_MARKER_RE = re.compile(r"\[(\d+)\]")


class QueryClass(StrEnum):
    """Classifier output classes for incoming user queries."""

    FACTUAL = "factual"
    CALCULATION = "calculation"
    LOOKUP = "lookup"
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"


class AgentRunStatus(StrEnum):
    """Terminal or interrupted status of an agent run."""

    ANSWERED = "answered"
    ABSTAINED = "abstained"
    NEEDS_CLARIFICATION = "needs_clarification"
    PENDING_APPROVAL = "pending_approval"
    REJECTED = "rejected"
    ERROR = "error"


class AbstainReason(StrEnum):
    """Explicit reason codes when the agent abstains."""

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    OUT_OF_SCOPE = "out_of_scope"
    CITATION_VALIDATION_FAILED = "citation_validation_failed"
    BUDGET_EXCEEDED = "budget_exceeded"


class MessageRole(StrEnum):
    """Conversation message author role."""

    USER = "user"
    ASSISTANT = "assistant"


class ApprovalStatus(StrEnum):
    """Approval gate state for a tool call."""

    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class Citation(BaseModel):
    """Validated citation linking an inline `[n]` marker to a retrieved chunk quote."""

    model_config = ConfigDict(frozen=True)

    marker: int = Field(ge=1)
    chunk_id: UUID | None = None
    tool_call_id: UUID | None = None
    document_title: str
    source_uri: str
    section_path: tuple[str, ...] = ()
    page: int | None = None
    quote: str = Field(min_length=1)
    claim_text: str = ""


class PendingApprovalInfo(BaseModel):
    """Pending consequential tool approval metadata (M7)."""

    model_config = ConfigDict(frozen=True)

    tool_call_id: UUID
    tool: str
    args: dict[str, object]
    reason: str


class UsageInfo(BaseModel):
    """Token, cost, and latency accounting for an agent run."""

    model_config = ConfigDict(frozen=True)

    latency_ms: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class AnswerPayload(BaseModel):
    """Strict response contract for `POST /api/v1/query` enforcing grounding invariants."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    status: AgentRunStatus
    answer: str
    citations: tuple[Citation, ...] = ()
    followup_question: str | None = None
    abstain_reason: AbstainReason | None = None
    pending_approval: PendingApprovalInfo | None = None
    usage: UsageInfo = Field(default_factory=UsageInfo)

    @model_validator(mode="after")
    def _enforce_grounding_invariants(self) -> Self:
        if self.status == AgentRunStatus.ANSWERED:
            if not self.citations:
                msg = "status='answered' requires at least one validated citation"
                raise ValueError(msg)
            markers = [c.marker for c in self.citations]
            if len(markers) != len(set(markers)):
                msg = "citation markers must be unique"
                raise ValueError(msg)
            marker_set = set(markers)
            referenced = {int(m) for m in _MARKER_RE.findall(self.answer)}
            if referenced != marker_set:
                msg = (
                    f"answer citation markers {sorted(referenced)} must match "
                    f"citations {sorted(marker_set)}"
                )
                raise ValueError(msg)
        elif self.status == AgentRunStatus.ABSTAINED:
            if self.citations:
                msg = "status='abstained' must have empty citations"
                raise ValueError(msg)
            if self.abstain_reason is None:
                msg = "status='abstained' requires abstain_reason"
                raise ValueError(msg)
        elif self.status == AgentRunStatus.NEEDS_CLARIFICATION:
            if self.citations:
                msg = "status='needs_clarification' must have empty citations"
                raise ValueError(msg)
            if not self.followup_question or not self.followup_question.strip():
                msg = "status='needs_clarification' requires followup_question"
                raise ValueError(msg)
        return self


class QueryOptions(BaseModel):
    """Retrieval options for `POST /api/v1/query`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = RetrievalMode.HYBRID
    rerank: bool = False
    collection_name: str | None = None


class QueryRequest(BaseModel):
    """Request body for `POST /api/v1/query`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    options: QueryOptions = Field(default_factory=QueryOptions)


# --- Structured LLM output schemas ---


class ClassifyOutput(BaseModel):
    """Structured output from the `classify` node."""

    model_config = ConfigDict(frozen=True)

    query_class: QueryClass
    followup_question: str | None = None


class GradeEvidenceOutput(BaseModel):
    """Structured output from the `grade_evidence` node."""

    model_config = ConfigDict(frozen=True)

    sufficient: bool
    missing: str = ""


class RewriteQueryOutput(BaseModel):
    """Structured output from the `rewrite_query` node."""

    model_config = ConfigDict(frozen=True)

    rewritten_query: str = Field(min_length=1, max_length=2000)


class DraftCitation(BaseModel):
    """Single citation produced by the `generate` node before deterministic validation."""

    model_config = ConfigDict(frozen=True)

    marker: int = Field(
        ge=1,
        description="Unique integer matching the exact inline [n] marker written in `answer`.",
    )
    chunk_id: UUID | None = Field(
        default=None,
        description="Exact UUID from the cited <passage chunk_id='...'> element.",
    )
    tool_call_id: UUID | None = None
    quote: str = Field(
        min_length=1,
        description="Verbatim word-for-word substring copied from the cited passage text.",
    )
    claim_text: str = Field(
        default="",
        description="Specific claim from `answer` supported by this quote.",
    )

    @model_validator(mode="after")
    def _validate_target(self) -> Self:
        if (self.chunk_id is None) == (self.tool_call_id is None):
            msg = "Citation must specify exactly one of chunk_id or tool_call_id"
            raise ValueError(msg)
        return self


class ToolSelectionOutput(BaseModel):
    """Structured output from the `tools` node selecting a single bounded tool call."""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1, max_length=64)
    args: dict[str, object] = Field(default_factory=dict)
    reason: str = ""


class GenerateOutput(BaseModel):
    """Structured output from the `generate` node."""

    model_config = ConfigDict(frozen=True)

    answer: str = Field(
        min_length=1,
        description=(
            "Answer prose containing inline bracketed markers like [1], [2] whose exact "
            "integer set matches `citations[].marker`."
        ),
    )
    citations: tuple[DraftCitation, ...] = Field(
        default=(),
        description="Non-empty list of citations; every marker must appear inline in `answer`.",
    )


# --- Trace & Run API response schemas ---


class AgentStepDTO(BaseModel):
    """Serialized execution step in an agent run trace."""

    model_config = ConfigDict(frozen=True)

    ordinal: int = Field(ge=0)
    node: str
    input: dict[str, object]
    output: dict[str, object]
    latency_ms: int = Field(ge=0)
    error: str | None = None
    created_at: datetime


class RetrievedPassageTraceDTO(BaseModel):
    """Serialized retrieved passage recorded for an agent run."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    rank: int = Field(ge=1)
    score: float
    stage: RetrievalStage
    attempt: int = Field(ge=1)


class CitationTraceDTO(BaseModel):
    """Serialized citation validation record for an agent run."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID | None = None
    tool_call_id: UUID | None = None
    ordinal: int = Field(ge=1)
    quote: str
    claim_text: str
    validated: bool
    validation_method: str


class ToolCallTraceDTO(BaseModel):
    """Serialized tool call record for an agent run trace."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    tool_name: str
    args: dict[str, object]
    result: dict[str, object] | None = None
    consequential: bool
    approval_status: ApprovalStatus
    decided_by: str | None = None
    decided_at: datetime | None = None
    error: str | None = None


class ApprovalDecisionRequest(BaseModel):
    """Request body for `POST /api/v1/approvals/{tool_call_id}`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    decided_by: str = Field(default="operator", min_length=1, max_length=120)
    reason: str = Field(default="", max_length=500)


class ApprovalDecisionResponse(BaseModel):
    """Response body for `POST /api/v1/approvals/{tool_call_id}`."""

    model_config = ConfigDict(frozen=True)

    tool_call_id: UUID
    approval_status: ApprovalStatus
    run_id: UUID
    answer: AnswerPayload


class AgentRunDetailResponse(BaseModel):
    """Response body for `GET /api/v1/runs/{run_id}`."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    conversation_id: UUID | None = None
    query: str
    query_class: QueryClass
    status: AgentRunStatus
    answer: AnswerPayload
    retrieval_config: dict[str, object]
    agent_policy: dict[str, object]
    model: str
    prompt_versions: dict[str, str]
    latency_ms: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    trace_id: str | None = None
    error: str | None = None
    git_sha: str
    created_at: datetime


class AgentRunTraceResponse(BaseModel):
    """Response body for `GET /api/v1/runs/{run_id}/trace`."""

    model_config = ConfigDict(frozen=True)

    run: AgentRunDetailResponse
    steps: tuple[AgentStepDTO, ...]
    retrieved_passages: tuple[RetrievedPassageTraceDTO, ...]
    citations: tuple[CitationTraceDTO, ...]
    tool_calls: tuple[ToolCallTraceDTO, ...] = ()
