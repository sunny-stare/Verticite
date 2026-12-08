"""Execute tool node: runs validated, approved tools and records results."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import append_step
from groundrag.errors import DomainValidationError
from groundrag.schemas.agent import ApprovalStatus

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def execute_tool_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Execute the validated tool call (enforcing approval invariant for consequential tools)."""
    started = time.perf_counter()
    pending = state.get("pending_tool_call")
    if pending is None:
        raise DomainValidationError("execute_tool_node called without pending_tool_call.")
    if pending.consequential and pending.approval_status != ApprovalStatus.APPROVED:
        raise DomainValidationError(
            f"Consequential tool '{pending.tool_name}' cannot execute without approval."
        )
    if deps.tools is None:
        raise DomainValidationError("execute_tool_node called without ToolRegistry.")

    tool = deps.tools.get(pending.tool_name)
    validated_args = deps.tools.validate_args(pending.tool_name, pending.args)
    tool_result = await tool.run(validated_args)
    latency_ms = int((time.perf_counter() - started) * 1000)

    completed = pending.model_copy(
        update={
            "result": tool_result.output,
            "summary": tool_result.summary,
            "error": tool_result.summary if tool_result.is_error else None,
        }
    )
    all_calls = [*state.get("tool_calls", []), completed]

    return {
        "pending_tool_call": None,
        "tool_calls": all_calls,
        "steps": append_step(
            state,
            node="execute_tool",
            input_data={"tool_name": completed.tool_name, "tool_call_id": str(completed.id)},
            output_data={"is_error": tool_result.is_error, "summary": tool_result.summary},
            latency_ms=latency_ms,
        ),
    }
