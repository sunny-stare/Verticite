"""Finalize node: constructs and validates the final `AnswerPayload`."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import append_step
from groundrag.schemas.agent import AgentRunStatus, AnswerPayload, UsageInfo

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def finalize_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Build the Pydantic-validated `AnswerPayload` enforcing all grounding invariants."""
    _ = deps
    started = time.perf_counter()
    status = state.get("status")
    if status is None:
        status = AgentRunStatus.ANSWERED
        answer = state.get("draft_answer", "")
        citations = tuple(state.get("validated_citations", []))
    else:
        answer = state.get("final_answer", "")
        citations = tuple(state.get("validated_citations", []))

    usage = UsageInfo(
        latency_ms=0,
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        cost_usd=state.get("cost_usd", 0.0),
    )
    payload = AnswerPayload(
        run_id=state["run_id"],
        status=status,
        answer=answer,
        citations=citations,
        followup_question=state.get("followup_question"),
        abstain_reason=state.get("abstain_reason"),
        usage=usage,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    return {
        "status": status,
        "payload": payload,
        "steps": append_step(
            state,
            node="finalize",
            input_data={"status": status.value},
            output_data={"citation_count": len(citations)},
            latency_ms=latency_ms,
        ),
    }
