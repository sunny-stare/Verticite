"""Classify node: routes user query into factual, ambiguous, out_of_scope, etc."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import accumulate_usage, append_step
from groundrag.llm.structured import generate_structured_with_retry, load_prompt
from groundrag.schemas.agent import ClassifyOutput, QueryClass

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def classify_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Classify the user query using `classify.md` prompt (never retrieved text)."""
    started = time.perf_counter()
    query = state["query"]
    template = load_prompt("classify")
    system, user = template.render(query=query)

    result = await generate_structured_with_retry(
        deps.llm,
        system=system,
        user=user,
        schema=ClassifyOutput,
        params=deps.llm_params,
        max_retries=1,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    classified = result.parsed

    update: dict[str, object] = {
        "query_class": classified.query_class,
        "active_query": query,
        "followup_question": classified.followup_question,
        **accumulate_usage(
            state,
            result,
            prompt_name=template.name,
            prompt_version=template.version,
        ),
        "steps": append_step(
            state,
            node="classify",
            input_data={"query": query},
            output_data={
                "query_class": classified.query_class.value,
                "has_followup": classified.followup_question is not None,
            },
            latency_ms=latency_ms,
        ),
    }
    if classified.query_class == QueryClass.AMBIGUOUS and not classified.followup_question:
        update["followup_question"] = (
            "Could you clarify which PostgreSQL topic you are asking about?"
        )
    return update
