"""Hard bounds and thresholds for LangGraph agent execution."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AgentPolicy(BaseModel):
    """Immutable policy limits enforced by the agent graph."""

    model_config = ConfigDict(frozen=True)

    max_retrieval_attempts: int = Field(default=2, ge=1, le=5)
    max_regenerations: int = Field(default=1, ge=0, le=3)
    max_tool_calls: int = Field(default=3, ge=0, le=10)
    recursion_limit: int = Field(default=25, ge=5, le=100)
    min_chunks_for_evidence: int = Field(default=1, ge=1, le=10)
    min_score_threshold: float = Field(default=0.0, ge=0.0)
    max_tokens_per_run: int = Field(default=32_000, ge=1000)
