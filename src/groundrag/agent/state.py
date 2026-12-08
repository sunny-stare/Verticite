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
    Citation,
    DraftCitation,
    QueryClass,
)
from groundrag.schemas.retrieval import RetrievalConfig, RetrievalStage, RetrievedChunk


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


@dataclass(frozen=True, slots=True)
class AgentDeps:
    """Constructor-injected dependencies for LangGraph agent nodes."""

    llm: LLMClient
    retriever: Retriever
    policy: AgentPolicy
    llm_params: LLMParams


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
    payload: AnswerPayload
