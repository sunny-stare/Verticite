"""LangGraph workflow builder and conditional routing for Agent v1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from langgraph.graph import END, START, StateGraph

from groundrag.agent.nodes import (
    abstain_node,
    ask_followup_node,
    classify_node,
    finalize_node,
    generate_node,
    grade_evidence_node,
    retrieve_node,
    rewrite_query_node,
    validate_citations_node,
)
from groundrag.agent.state import AgentDeps, AgentState
from groundrag.schemas.agent import AbstainReason, QueryClass

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


def _route_after_classify(state: AgentState) -> Literal["abstain", "ask_followup", "retrieve"]:
    qclass = state.get("query_class", QueryClass.FACTUAL)
    if qclass in {QueryClass.OUT_OF_SCOPE, QueryClass.CHITCHAT}:
        return "abstain"
    if qclass == QueryClass.AMBIGUOUS:
        return "ask_followup"
    return "retrieve"


def _within_token_budget(state: AgentState, deps: AgentDeps) -> bool:
    total = state.get("input_tokens", 0) + state.get("output_tokens", 0)
    return total < deps.policy.max_tokens_per_run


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
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Build and compile the bounded LangGraph workflow for Agent v1."""

    async def _classify(state: AgentState) -> dict[str, object]:
        return await classify_node(state, deps)

    async def _retrieve(state: AgentState) -> dict[str, object]:
        return await retrieve_node(state, deps)

    async def _grade(state: AgentState) -> dict[str, object]:
        result = await grade_evidence_node(state, deps)
        if not result.get("evidence_sufficient", False) and not _within_token_budget(state, deps):
            result["abstain_reason"] = AbstainReason.BUDGET_EXCEEDED
        return result

    async def _rewrite(state: AgentState) -> dict[str, object]:
        return await rewrite_query_node(state, deps)

    async def _generate(state: AgentState) -> dict[str, object]:
        return await generate_node(state, deps)

    async def _validate(state: AgentState) -> dict[str, object]:
        return await validate_citations_node(state, deps)

    async def _abstain(state: AgentState) -> dict[str, object]:
        return await abstain_node(state, deps)

    async def _followup(state: AgentState) -> dict[str, object]:
        return await ask_followup_node(state, deps)

    async def _finalize(state: AgentState) -> dict[str, object]:
        return await finalize_node(state, deps)

    graph: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)
    graph.add_node("classify", _classify)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("grade_evidence", _grade)
    graph.add_node("rewrite_query", _rewrite)
    graph.add_node("generate", _generate)
    graph.add_node("validate_citations", _validate)
    graph.add_node("abstain", _abstain)
    graph.add_node("ask_followup", _followup)
    graph.add_node("finalize", _finalize)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {
            "abstain": "abstain",
            "ask_followup": "ask_followup",
            "retrieve": "retrieve",
        },
    )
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

    return graph.compile()
