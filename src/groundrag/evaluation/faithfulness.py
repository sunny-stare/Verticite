"""Claim-level faithfulness evaluation using a judge `LLMClient`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from groundrag.llm.base import LLMClient, LLMParams
from groundrag.llm.structured import generate_structured_with_retry, load_prompt
from groundrag.schemas.agent import AgentRunStatus, AnswerPayload

if TYPE_CHECKING:
    from collections.abc import Sequence


class ClaimSupportItem(BaseModel):
    """Single decomposed claim and whether cited evidence supports it."""

    model_config = ConfigDict(frozen=True)

    claim: str = Field(min_length=1)
    supported: bool
    rationale: str = ""


class FaithfulnessJudgeOutput(BaseModel):
    """Structured output returned by the faithfulness judge LLM."""

    model_config = ConfigDict(frozen=True)

    claims: tuple[ClaimSupportItem, ...] = ()


class FaithfulnessReport(BaseModel):
    """Computed claim-level faithfulness score and judge breakdown."""

    model_config = ConfigDict(frozen=True)

    score: float | None = None
    total_claims: int = 0
    supported_claims: int = 0
    claims: tuple[ClaimSupportItem, ...] = ()
    cost_usd: float = 0.0


def compute_faithfulness_score(claims: Sequence[ClaimSupportItem]) -> float:
    """Compute fraction of claims marked supported (0.0 if empty)."""
    if not claims:
        return 0.0
    supported = sum(1 for c in claims if c.supported)
    return supported / len(claims)


async def evaluate_faithfulness(
    answer: AnswerPayload,
    judge_llm: LLMClient,
    *,
    params: LLMParams | None = None,
) -> FaithfulnessReport:
    """Decompose `answer.answer` into claims and judge support against cited quotes."""
    if answer.status != AgentRunStatus.ANSWERED or not answer.citations:
        return FaithfulnessReport(score=None, total_claims=0, supported_claims=0)

    quotes_block = "\n".join(
        f"[{c.marker}] ({c.document_title}): {c.quote}" for c in answer.citations
    )
    template = load_prompt("judge_faithfulness")
    system, user = template.render(answer=answer.answer, quotes=quotes_block)
    result = await generate_structured_with_retry(
        judge_llm,
        system=system,
        user=user,
        schema=FaithfulnessJudgeOutput,
        params=params or LLMParams(),
        max_retries=1,
    )
    claims = result.parsed.claims
    supported_count = sum(1 for c in claims if c.supported)
    return FaithfulnessReport(
        score=compute_faithfulness_score(claims),
        total_claims=len(claims),
        supported_claims=supported_count,
        claims=claims,
        cost_usd=result.cost_usd,
    )
