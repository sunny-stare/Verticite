"""Grade evidence node: deterministic pre-filter followed by LLM sufficiency check."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import (
    accumulate_usage,
    append_step,
    format_evidence_block,
)
from groundrag.llm.structured import generate_structured_with_retry, load_prompt
from groundrag.schemas.agent import GradeEvidenceOutput

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def grade_evidence_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Check whether retrieved chunks are sufficient to answer the query."""
    started = time.perf_counter()
    chunks = state.get("retrieved_chunks", [])
    query = state["query"]

    if len(chunks) < deps.policy.min_chunks_for_evidence:
        latency_ms = int((time.perf_counter() - started) * 1000)
        return {
            "evidence_sufficient": False,
            "missing_evidence": "No passages met minimum chunk count.",
            "steps": append_step(
                state,
                node="grade_evidence",
                input_data={"num_chunks": len(chunks)},
                output_data={"sufficient": False, "reason": "below_min_chunks"},
                latency_ms=latency_ms,
            ),
        }

    top_score = max(c.score for c in chunks)
    if top_score < deps.policy.min_score_threshold:
        latency_ms = int((time.perf_counter() - started) * 1000)
        return {
            "evidence_sufficient": False,
            "missing_evidence": "Top retrieval score below threshold.",
            "steps": append_step(
                state,
                node="grade_evidence",
                input_data={"num_chunks": len(chunks), "top_score": top_score},
                output_data={"sufficient": False, "reason": "below_min_score"},
                latency_ms=latency_ms,
            ),
        }

    template = load_prompt("grade_evidence")
    system, user = template.render(
        query=query,
        evidence=format_evidence_block(chunks),
    )
    result = await generate_structured_with_retry(
        deps.llm,
        system=system,
        user=user,
        schema=GradeEvidenceOutput,
        params=deps.llm_params,
        max_retries=1,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    graded = result.parsed

    return {
        "evidence_sufficient": graded.sufficient,
        "missing_evidence": graded.missing,
        **accumulate_usage(
            state,
            result,
            prompt_name=template.name,
            prompt_version=template.version,
        ),
        "steps": append_step(
            state,
            node="grade_evidence",
            input_data={"num_chunks": len(chunks)},
            output_data={"sufficient": graded.sufficient, "missing": graded.missing},
            latency_ms=latency_ms,
        ),
    }
