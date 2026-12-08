"""Shared helpers for LangGraph agent nodes (trace recording, usage, evidence formatting)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from groundrag.agent.state import AgentState, StepRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import BaseModel

    from groundrag.llm.base import LLMResult
    from groundrag.schemas.retrieval import RetrievedChunk


def append_step(
    state: AgentState,
    *,
    node: str,
    input_data: dict[str, object],
    output_data: dict[str, object],
    latency_ms: int,
    error: str | None = None,
) -> list[StepRecord]:
    """Return a new `steps` list with the current node step appended."""
    existing = list(state.get("steps", []))
    record = StepRecord(
        ordinal=len(existing),
        node=node,
        input=input_data,
        output=output_data,
        latency_ms=max(0, latency_ms),
        error=error,
    )
    return [*existing, record]


def accumulate_usage[T: BaseModel](
    state: AgentState,
    result: LLMResult[T],
    *,
    prompt_name: str,
    prompt_version: str,
) -> dict[str, object]:
    """Compute updated token, cost, model, and prompt_versions fields."""
    versions = dict(state.get("prompt_versions", {}))
    versions[prompt_name] = prompt_version
    return {
        "input_tokens": state.get("input_tokens", 0) + result.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + result.output_tokens,
        "cost_usd": round(state.get("cost_usd", 0.0) + result.cost_usd, 6),
        "model_used": result.model,
        "prompt_versions": versions,
    }


def format_evidence_block(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks as delimited untrusted data blocks for LLM prompts."""
    if not chunks:
        return "(no passages retrieved)"
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        section = " > ".join(chunk.section_path) if chunk.section_path else "N/A"
        blocks.append(
            f'<passage index="{idx}" chunk_id="{chunk.chunk_id}" '
            f'title="{chunk.document_title}" section="{section}">\n'
            f"{chunk.text}\n"
            "</passage>"
        )
    return "\n\n".join(blocks)
