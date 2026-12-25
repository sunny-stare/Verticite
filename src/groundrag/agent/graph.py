"""LangGraph workflow builder and conditional routing for Agent v1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from langgraph.graph import END, START, StateGraph

from groundrag.agent.nodes import (
    abstain_node,
    approval_gate_node,
    ask_followup_node,
    classify_node,
    execute_tool_node,
    finalize_node,
    generate_node,
    grade_evidence_node,
    retrieve_node,
    rewrite_query_node,
    tools_node,
    validate_citations_node,
)
from groundrag.agent.state import AgentDeps, AgentState
from groundrag.schemas.agent import AbstainReason, QueryClass

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph


def _route_after_classify(
    state: AgentState,
    deps: AgentDeps,
) -> Literal["abstain", "ask_followup", "tools", "retrieve"]:
    qclass = state.get("query_class", QueryClass.FACTUAL)
    if qclass in {QueryClass.OUT_OF_SCOPE, QueryClass.CHITCHAT}:
        return "abstain"
    if qclass == QueryClass.AMBIGUOUS:
        return "ask_followup"
    if qclass in {QueryClass.CALCULATION, QueryClass.LOOKUP} and deps.tools is not None:
        return "tools"
    return "retrieve"


def _route_after_tools(state: AgentState) -> Literal["abstain", "approval_gate"]:
    if state.get("tool_rejected", False):
        return "abstain"
    return "approval_gate"


def _route_after_approval(state: AgentState) -> Literal["finalize", "execute_tool"]:
    if state.get("tool_rejected", False):
        return "finalize"
    return "execute_tool"


def _within_token_budget(state: AgentState, deps: AgentDeps) -> bool:
    total = state.get("input_tokens", 0) + state.get("output_tokens", 0)
    return total < deps.policy.max_tokens_per_run


def _result_within_token_budget(
    state: AgentState,
    result: dict[str, object],
    deps: AgentDeps,
) -> bool:
    in_tok = result.get("input_tokens", state.get("input_tokens", 0))
    out_tok = result.get("output_tokens", state.get("output_tokens", 0))
    in_val = in_tok if isinstance(in_tok, int) else 0
    out_val = out_tok if isinstance(out_tok, int) else 0
    return (in_val + out_val) < deps.policy.max_tokens_per_run


def _route_after_grade(
    state: AgentState,
    deps: AgentDeps,
) -> Literal["generate", "rewrite_query", "abstain"]:
    if state.get("evidence_sufficient", False):
        return "generate"
    attempts = state.get("retrieval_attempt", 0)
    if attempts < deps.policy.max_retrieval_attempts and _within_token_budget(state, deps):
        return "rewrite_query"
    return "abstain"


def _route_after_validate(
    state: AgentState,
    deps: AgentDeps,
) -> Literal["finalize", "generate", "abstain"]:
    if state.get("validation_valid", False):
        return "finalize"
    regen_count = state.get("regeneration_count", 0)
    if regen_count <= deps.policy.max_regenerations and _within_token_budget(state, deps):
        return "generate"
    return "abstain"


def build_agent_graph(
    deps: AgentDeps,
    *,
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Build and compile the bounded LangGraph workflow for Agent v1+tools."""

    async def _classify(state: AgentState) -> dict[str, object]:
        return await classify_node(state, deps)

    async def _retrieve(state: AgentState) -> dict[str, object]:
        return await retrieve_node(state, deps)

    async def _grade(state: AgentState) -> dict[str, object]:
        result = await grade_evidence_node(state, deps)
        if not result.get("evidence_sufficient", False) and not _result_within_token_budget(
            state, result, deps
        ):
            result["abstain_reason"] = AbstainReason.BUDGET_EXCEEDED
        return result

    async def _rewrite(state: AgentState) -> dict[str, object]:
        return await rewrite_query_node(state, deps)

    async def _generate(state: AgentState) -> dict[str, object]:
        return await generate_node(state, deps)

    async def _validate(state: AgentState) -> dict[str, object]:
        result = await validate_citations_node(state, deps)
        if not result.get("validation_valid", False) and not _result_within_token_budget(
            state, result, deps
        ):
            result["abstain_reason"] = AbstainReason.BUDGET_EXCEEDED
        return result

    async def _abstain(state: AgentState) -> dict[str, object]:
        return await abstain_node(state, deps)

    async def _followup(state: AgentState) -> dict[str, object]:
        return await ask_followup_node(state, deps)

    async def _finalize(state: AgentState) -> dict[str, object]:
        return await finalize_node(state, deps)

    async def _tools(state: AgentState) -> dict[str, object]:
        return await tools_node(state, deps)

    async def _approval(state: AgentState) -> dict[str, object]:
        return await approval_gate_node(state, deps)

    async def _execute_tool(state: AgentState) -> dict[str, object]:
        return await execute_tool_node(state, deps)

    graph: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)
    graph.add_node("classify", _classify)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("grade_evidence", _grade)
    graph.add_node("rewrite_query", _rewrite)
    graph.add_node("tools", _tools)
    graph.add_node("approval_gate", _approval)
    graph.add_node("execute_tool", _execute_tool)
    graph.add_node("generate", _generate)
    graph.add_node("validate_citations", _validate)
    graph.add_node("abstain", _abstain)
    graph.add_node("ask_followup", _followup)
    graph.add_node("finalize", _finalize)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda state: _route_after_classify(state, deps),
        {
            "abstain": "abstain",
            "ask_followup": "ask_followup",
            "tools": "tools",
            "retrieve": "retrieve",
        },
    )
    graph.add_conditional_edges(
        "tools",
        _route_after_tools,
        {"abstain": "abstain", "approval_gate": "approval_gate"},
    )
    graph.add_conditional_edges(
        "approval_gate",
        _route_after_approval,
        {"finalize": "finalize", "execute_tool": "execute_tool"},
    )
    graph.add_edge("execute_tool", "generate")
    graph.add_edge("retrieve", "grade_evidence")
    graph.add_conditional_edges(
        "grade_evidence",
        lambda state: _route_after_grade(state, deps),
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "validate_citations")
    graph.add_conditional_edges(
        "validate_citations",
        lambda state: _route_after_validate(state, deps),
        {
            "finalize": "finalize",
            "generate": "generate",
            "abstain": "abstain",
        },
    )
    graph.add_edge("abstain", "finalize")
    graph.add_edge("ask_followup", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
