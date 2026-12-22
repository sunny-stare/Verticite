"""Generate node: synthesizes a cited draft answer from delimited evidence passages."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import (
    accumulate_usage,
    append_step,
    format_evidence_block,
)
from groundrag.llm.structured import generate_structured_with_retry, load_prompt
from groundrag.schemas.agent import GenerateOutput

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def generate_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Generate a draft answer with inline `[n]` markers and verbatim quotes."""
    started = time.perf_counter()
    query = state["query"]
    chunks = state.get("retrieved_chunks", [])
    tool_calls = state.get("tool_calls", [])
    feedback = state.get("validation_feedback", "")
    feedback_block = (
        f"<validation_error>\nPrevious draft failed citation validation: {feedback}\n"
        "Rewrite `answer` and `citations` so every inline [n] marker inside `answer` "
        "EXACTLY matches a unique `citations[].marker` and every `quote` is a verbatim "
        "substring of its passage.\n</validation_error>\n\n"
        if feedback
        else ""
    )

    template = load_prompt("generate")
    system, user = template.render(
        query=query,
        evidence=format_evidence_block(chunks, tool_calls),
        validation_feedback=feedback_block,
    )

    result = await generate_structured_with_retry(
        deps.llm,
        system=system,
        user=user,
        schema=GenerateOutput,
        params=deps.llm_params,
        max_retries=1,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    generated = result.parsed

    return {
        "draft_answer": generated.answer,
        "draft_citations": list(generated.citations),
        **accumulate_usage(
            state,
            result,
            prompt_name=template.name,
            prompt_version=template.version,
        ),
        "steps": append_step(
            state,
            node="generate",
            input_data={"num_chunks": len(chunks), "has_feedback": bool(feedback)},
            output_data={
                "answer_chars": len(generated.answer),
                "num_citations": len(generated.citations),
            },
            latency_ms=latency_ms,
        ),
    }
