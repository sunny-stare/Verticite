"""Validate citations node: deterministic check of quotes and `[n]` markers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.citation_validator import validate_citations
from groundrag.agent.nodes._common import append_step
from groundrag.schemas.agent import AbstainReason

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


async def validate_citations_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Validate draft citations deterministically; increment regeneration count on failure."""
    _ = deps
    started = time.perf_counter()
    draft_answer = state.get("draft_answer", "")
    draft_citations = state.get("draft_citations", [])
    chunks = state.get("retrieved_chunks", [])
    tool_calls = state.get("tool_calls", [])

    outcome = validate_citations(
        answer_text=draft_answer,
        draft_citations=draft_citations,
        retrieved_chunks=chunks,
        tool_calls=tool_calls,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    regen_count = state.get("regeneration_count", 0)
    if not outcome.valid:
        regen_count += 1

    serialized_records: list[dict[str, object]] = [
        {
            "chunk_id": rec.chunk_id_str,
            "tool_call_id": rec.tool_call_id_str,
            "ordinal": rec.ordinal,
            "quote": rec.quote,
            "claim_text": rec.claim_text,
            "validated": rec.validated,
            "validation_method": rec.validation_method,
        }
        for rec in outcome.records
    ]

    return {
        "validation_valid": outcome.valid,
        "validation_feedback": outcome.reason or "",
        "validated_citations": list(outcome.validated_citations),
        "citation_records": serialized_records,
        "regeneration_count": regen_count,
        "abstain_reason": None if outcome.valid else AbstainReason.CITATION_VALIDATION_FAILED,
        "steps": append_step(
            state,
            node="validate_citations",
            input_data={"num_draft_citations": len(draft_citations)},
            output_data={
                "valid": outcome.valid,
                "reason": outcome.reason,
                "regeneration_count": regen_count,
            },
            latency_ms=latency_ms,
        ),
    }
