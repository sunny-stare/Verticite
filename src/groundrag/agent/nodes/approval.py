"""Approval gate node: pauses consequential tool execution via LangGraph `interrupt`."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast

from langgraph.types import interrupt

from groundrag.agent.nodes._common import append_step
from groundrag.errors import DomainValidationError
from groundrag.schemas.agent import AgentRunStatus, ApprovalStatus

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def approval_gate_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Require explicit human approval before any consequential tool runs."""
    _ = deps
    started = time.perf_counter()
    pending = state.get("pending_tool_call")
    if pending is None:
        raise DomainValidationError("approval_gate_node called without pending_tool_call.")

    if not pending.consequential:
        latency_ms = int((time.perf_counter() - started) * 1000)
        return {
            "tool_rejected": False,
            "steps": append_step(
                state,
                node="approval_gate",
                input_data={"tool_name": pending.tool_name, "consequential": False},
                output_data={"approval_status": ApprovalStatus.NOT_REQUIRED.value},
                latency_ms=latency_ms,
            ),
        }

    decision_raw = interrupt(
        {
            "tool_call_id": str(pending.id),
            "tool": pending.tool_name,
            "args": pending.args,
            "reason": pending.reason,
        }
    )
    decision = cast("dict[str, object]", decision_raw) if isinstance(decision_raw, dict) else {}
    approved = bool(decision.get("approved", False))
    decided_by = str(decision.get("decided_by", "operator"))
    latency_ms = int((time.perf_counter() - started) * 1000)

    if not approved:
        rejected_record = pending.model_copy(
            update={
                "approval_status": ApprovalStatus.REJECTED,
                "decided_by": decided_by,
            }
        )
        all_calls = [*state.get("tool_calls", []), rejected_record]
        return {
            "pending_tool_call": None,
            "tool_calls": all_calls,
            "tool_rejected": True,
            "status": AgentRunStatus.REJECTED,
            "final_answer": f"Execution of tool '{pending.tool_name}' was rejected.",
            "validated_citations": [],
            "steps": append_step(
                state,
                node="approval_gate",
                input_data={"tool_name": pending.tool_name, "consequential": True},
                output_data={"approval_status": ApprovalStatus.REJECTED.value},
                latency_ms=latency_ms,
            ),
        }

    approved_record = pending.model_copy(
        update={
            "approval_status": ApprovalStatus.APPROVED,
            "decided_by": decided_by,
        }
    )
    return {
        "pending_tool_call": approved_record,
        "tool_rejected": False,
        "steps": append_step(
            state,
            node="approval_gate",
            input_data={"tool_name": pending.tool_name, "consequential": True},
            output_data={"approval_status": ApprovalStatus.APPROVED.value},
            latency_ms=latency_ms,
        ),
    }
