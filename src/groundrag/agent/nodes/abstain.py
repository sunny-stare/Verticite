"""Abstain node: produces a fixed refusal template when answering is unsafe or unsupported."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import append_step
from groundrag.schemas.agent import AbstainReason, AgentRunStatus, QueryClass

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState

_REFUSAL_TEMPLATES: dict[AbstainReason, str] = {
    AbstainReason.OUT_OF_SCOPE: (
        "I can only answer questions grounded in the indexed PostgreSQL 16 documentation corpus. "
        "This request is outside that scope."
    ),
    AbstainReason.INSUFFICIENT_EVIDENCE: (
        "I could not find sufficient evidence in the indexed documentation to answer "
        "your question reliably."
    ),
    AbstainReason.CITATION_VALIDATION_FAILED: (
        "I could not verify exact supporting citations for a grounded answer, so I must abstain."
    ),
    AbstainReason.BUDGET_EXCEEDED: (
        "This query exceeded the per-run execution budget before a verified answer "
        "could be produced."
    ),
}


def _resolve_abstain_reason(state: AgentState) -> AbstainReason:
    explicit = state.get("abstain_reason")
    if explicit is not None:
        return explicit
    qclass = state.get("query_class")
    if qclass in {QueryClass.OUT_OF_SCOPE, QueryClass.CHITCHAT}:
        return AbstainReason.OUT_OF_SCOPE
    return AbstainReason.INSUFFICIENT_EVIDENCE


async def abstain_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Set terminal abstention status with fixed refusal text and empty citations."""
    _ = deps
    started = time.perf_counter()
    reason = _resolve_abstain_reason(state)
    answer = _REFUSAL_TEMPLATES[reason]
    latency_ms = int((time.perf_counter() - started) * 1000)

    return {
        "status": AgentRunStatus.ABSTAINED,
        "abstain_reason": reason,
        "final_answer": answer,
        "validated_citations": [],
        "followup_question": None,
        "steps": append_step(
            state,
            node="abstain",
            input_data={"query_class": state.get("query_class", QueryClass.FACTUAL).value},
            output_data={"abstain_reason": reason.value},
            latency_ms=latency_ms,
        ),
    }
