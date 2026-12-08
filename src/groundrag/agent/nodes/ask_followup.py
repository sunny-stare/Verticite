"""Ask-followup node: requests clarification for ambiguous queries."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import append_step
from groundrag.schemas.agent import AgentRunStatus

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState

_DEFAULT_FOLLOWUP = (
    "Could you clarify which PostgreSQL 16 feature or behavior you are asking about?"
)


async def ask_followup_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Set `needs_clarification` status with a follow-up question."""
    _ = deps
    started = time.perf_counter()
    question = (state.get("followup_question") or "").strip() or _DEFAULT_FOLLOWUP
    latency_ms = int((time.perf_counter() - started) * 1000)

    return {
        "status": AgentRunStatus.NEEDS_CLARIFICATION,
        "followup_question": question,
        "final_answer": question,
        "validated_citations": [],
        "abstain_reason": None,
        "steps": append_step(
            state,
            node="ask_followup",
            input_data={"query": state["query"]},
            output_data={"followup_question": question},
            latency_ms=latency_ms,
        ),
    }
