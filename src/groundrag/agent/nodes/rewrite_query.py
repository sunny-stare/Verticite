"""Rewrite query node: reformulates query when initial evidence is insufficient."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import accumulate_usage, append_step
from groundrag.llm.structured import generate_structured_with_retry, load_prompt
from groundrag.schemas.agent import RewriteQueryOutput

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def rewrite_query_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Rewrite the user query to improve retrieval recall on retry."""
    started = time.perf_counter()
    query = state["query"]
    missing = state.get("missing_evidence", "More specific documentation needed.")
    template = load_prompt("rewrite_query")
    system, user = template.render(query=query, missing=missing)

    result = await generate_structured_with_retry(
        deps.llm,
        system=system,
        user=user,
        schema=RewriteQueryOutput,
        params=deps.llm_params,
        max_retries=1,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    rewritten = result.parsed.rewritten_query

    return {
        "active_query": rewritten,
        **accumulate_usage(
            state,
            result,
            prompt_name=template.name,
            prompt_version=template.version,
        ),
        "steps": append_step(
            state,
            node="rewrite_query",
            input_data={"query": query, "missing": missing},
            output_data={"rewritten_query": rewritten},
            latency_ms=latency_ms,
        ),
    }
