"""Answer correctness, abstention quality, and human spot-check agreement metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from groundrag.errors import DomainValidationError
from groundrag.llm.base import LLMClient, LLMParams
from groundrag.llm.structured import generate_structured_with_retry, load_prompt

if TYPE_CHECKING:
    from collections.abc import Sequence


class CorrectnessJudgeOutput(BaseModel):
    """Structured output returned by the correctness judge LLM."""

    model_config = ConfigDict(frozen=True)

    correct: bool
    rationale: str = ""


class CorrectnessResult(BaseModel):
    """Correctness evaluation result with judge cost."""

    model_config = ConfigDict(frozen=True)

    correct: bool
    rationale: str = ""
    cost_usd: float = 0.0


class HumanAgreementReport(BaseModel):
    """Agreement between LLM judge labels and human spot-check labels."""

    model_config = ConfigDict(frozen=True)

    sample_size: int
    raw_agreement: float
    cohens_kappa: float


def evaluate_abstention(*, answerable: bool, abstained: bool) -> bool:
    """Return True iff abstention matches question answerability."""
    if not answerable:
        return abstained
    return not abstained


def compute_abstention_rates(
    outcomes: Sequence[tuple[bool, bool]],
) -> tuple[float | None, float | None]:
    """Compute `(unanswerable_abstain_rate, false_abstain_rate)` from `(answerable, abstained)`."""
    unanswerable = [abstained for answerable, abstained in outcomes if not answerable]
    answerable_list = [abstained for answerable, abstained in outcomes if answerable]
    unanswerable_rate = (
        sum(1 for a in unanswerable if a) / len(unanswerable) if unanswerable else None
    )
    false_abstain_rate = (
        sum(1 for a in answerable_list if a) / len(answerable_list) if answerable_list else None
    )
    return unanswerable_rate, false_abstain_rate


def compute_human_agreement(
    judge_labels: Sequence[bool],
    human_labels: Sequence[bool],
) -> HumanAgreementReport:
    """Compute raw agreement and Cohen's kappa for a human spot-check sample."""
    if len(judge_labels) != len(human_labels) or not judge_labels:
        raise DomainValidationError(
            "judge_labels and human_labels must be non-empty equal lengths."
        )
    n = len(judge_labels)
    agree = sum(1 for j, h in zip(judge_labels, human_labels, strict=True) if j == h)
    p_obs = agree / n

    j_pos = sum(1 for j in judge_labels if j) / n
    h_pos = sum(1 for h in human_labels if h) / n
    p_exp = (j_pos * h_pos) + ((1.0 - j_pos) * (1.0 - h_pos))
    kappa = 1.0 if p_exp == 1.0 else (p_obs - p_exp) / (1.0 - p_exp)
    return HumanAgreementReport(
        sample_size=n,
        raw_agreement=p_obs,
        cohens_kappa=kappa,
    )


async def evaluate_correctness(
    *,
    query: str,
    answer_text: str,
    reference_answer: str,
    judge_llm: LLMClient,
    params: LLMParams | None = None,
) -> CorrectnessResult:
    """Evaluate `answer_text` against `reference_answer` using `judge_correctness.md`."""
    template = load_prompt("judge_correctness")
    system, user = template.render(
        query=query,
        reference_answer=reference_answer,
        answer=answer_text,
    )
    result = await generate_structured_with_retry(
        judge_llm,
        system=system,
        user=user,
        schema=CorrectnessJudgeOutput,
        params=params or LLMParams(),
        max_retries=1,
    )
    return CorrectnessResult(
        correct=result.parsed.correct,
        rationale=result.parsed.rationale,
        cost_usd=result.cost_usd,
    )
