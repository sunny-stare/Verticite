"""LangGraph agent state and injected dependencies."""

from dataclasses import dataclass
from typing import TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from groundrag.agent.policies import AgentPolicy
from groundrag.llm.base import LLMClient, LLMParams
from groundrag.retrieval.base import Retriever
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunStatus,
    AnswerPayload,
    ApprovalStatus,
    Citation,
    DraftCitation,
    QueryClass,
)
from groundrag.schemas.retrieval import RetrievalConfig, RetrievalStage, RetrievedChunk
from groundrag.tools.registry import ToolRegistry


class StepRecord(BaseModel):
    """In-memory trace record for a single LangGraph node execution."""

    model_config = ConfigDict(frozen=True)

    ordinal: int
    node: str
    input: dict[str, object]
    output: dict[str, object]
    latency_ms: int
    error: str | None = None


class PassageRecord(BaseModel):
    """In-memory trace record for a retrieved passage."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    rank: int
    score: float
    stage: RetrievalStage
    attempt: int


class ToolCallRecord(BaseModel):
    """In-memory trace record for a bounded tool invocation."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    tool_name: str
    args: dict[str, object]
    result: dict[str, object] | None = None
    summary: str = ""
    consequential: bool = False
    approval_status: ApprovalStatus = ApprovalStatus.NOT_REQUIRED
    decided_by: str | None = None
    reason: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AgentDeps:
    """Constructor-injected dependencies for LangGraph agent nodes."""

    llm: LLMClient
    retriever: Retriever
    policy: AgentPolicy
    llm_params: LLMParams
    tools: ToolRegistry | None = None
    entailment_check: bool = False
    verifier_llm: LLMClient | None = None
    verifier_llm_params: LLMParams | None = None


class AgentState(TypedDict, total=False):
    """Mutable state dictionary passed between LangGraph nodes."""

    run_id: UUID
    query: str
    active_query: str
    retrieval_config: RetrievalConfig
    query_class: QueryClass
    retrieval_attempt: int
    regeneration_count: int
    retrieved_chunks: list[RetrievedChunk]
    all_passages: list[PassageRecord]
    evidence_sufficient: bool
    missing_evidence: str
    draft_answer: str
    draft_citations: list[DraftCitation]
    validation_valid: bool
    validation_feedback: str
    validated_citations: list[Citation]
    citation_records: list[dict[str, object]]
    status: AgentRunStatus
    final_answer: str
    followup_question: str | None
    abstain_reason: AbstainReason | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model_used: str
    prompt_versions: dict[str, str]
    steps: list[StepRecord]
    tool_calls: list[ToolCallRecord]
    pending_tool_call: ToolCallRecord | None
    tool_call_count: int
    tool_rejected: bool
    payload: AnswerPayload
