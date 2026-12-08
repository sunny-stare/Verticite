"""Tools node: selects a bounded tool from the user query and validates its args."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING
from uuid import uuid4

from groundrag.agent.nodes._common import accumulate_usage, append_step
from groundrag.agent.state import ToolCallRecord
from groundrag.errors import DomainValidationError
from groundrag.llm.structured import generate_structured_with_retry, load_prompt
from groundrag.schemas.agent import AbstainReason, ApprovalStatus, ToolSelectionOutput

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def tools_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Select and validate a single tool call strictly from the user query."""
    started = time.perf_counter()
    query = state["query"]
    current_count = state.get("tool_call_count", 0)

    if current_count >= deps.policy.max_tool_calls:
        latency_ms = int((time.perf_counter() - started) * 1000)
        return {
            "tool_rejected": True,
            "abstain_reason": AbstainReason.BUDGET_EXCEEDED,
            "steps": append_step(
                state,
                node="tools",
                input_data={"query": query, "tool_call_count": current_count},
                output_data={"blocked": True, "reason": "max_tool_calls_exceeded"},
                latency_ms=latency_ms,
            ),
        }

    if deps.tools is None or not deps.tools.list_tools():
        raise DomainValidationError("Tools node invoked without a configured ToolRegistry.")

    template = load_prompt("select_tool")
    system, user = template.render(
        query=query,
        tools=deps.tools.describe_for_prompt(),
    )
    result = await generate_structured_with_retry(
        deps.llm,
        system=system,
        user=user,
        schema=ToolSelectionOutput,
        params=deps.llm_params,
        max_retries=1,
    )
    sel = result.parsed
    validated_args = deps.tools.validate_args(sel.tool_name, sel.args)
    tool = deps.tools.get(sel.tool_name)

    record = ToolCallRecord(
        id=uuid4(),
        tool_name=tool.name,
        args=validated_args.model_dump(mode="json"),
        consequential=tool.consequential,
        approval_status=(
            ApprovalStatus.PENDING if tool.consequential else ApprovalStatus.NOT_REQUIRED
        ),
        reason=sel.reason or f"Execute {tool.name} for user query",
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    return {
        "pending_tool_call": record,
        "tool_call_count": current_count + 1,
        "tool_rejected": False,
        **accumulate_usage(
            state,
            result,
            prompt_name=template.name,
            prompt_version=template.version,
        ),
        "steps": append_step(
            state,
            node="tools",
            input_data={"query": query},
            output_data={
                "tool_name": record.tool_name,
                "consequential": record.consequential,
                "tool_call_id": str(record.id),
            },
            latency_ms=latency_ms,
        ),
    }
