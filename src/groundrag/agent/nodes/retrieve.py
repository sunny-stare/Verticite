"""Retrieve node: fetches candidate passages from the configured `Retriever`."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import append_step
from groundrag.agent.state import PassageRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.agent.state import AgentDeps, AgentState
    from groundrag.schemas.retrieval import RetrievedChunk


def _merge_chunks(
    existing: Sequence[RetrievedChunk],
    incoming: Sequence[RetrievedChunk],
    *,
    limit: int,
) -> list[RetrievedChunk]:
    """Merge unique chunks across attempts, keeping the highest score per `chunk_id`."""
    best_by_id = {c.chunk_id: c for c in existing}
    for chunk in incoming:
        prev = best_by_id.get(chunk.chunk_id)
        if prev is None or chunk.score > prev.score:
            best_by_id[chunk.chunk_id] = chunk
    ordered = sorted(best_by_id.values(), key=lambda c: c.score, reverse=True)[:limit]
    return [c.model_copy(update={"rank": idx}) for idx, c in enumerate(ordered, start=1)]


async def retrieve_node(state: AgentState, deps: AgentDeps) -> dict[str, object]:
    """Execute retrieval for `active_query` and record retrieved passages."""
    started = time.perf_counter()
    query = state.get("active_query") or state["query"]
    attempt = state.get("retrieval_attempt", 0) + 1
    cfg = state["retrieval_config"]

    chunks = await deps.retriever.retrieve(query, cfg)
    latency_ms = int((time.perf_counter() - started) * 1000)

    new_passages = [
        PassageRecord(
            chunk_id=chunk.chunk_id,
            rank=chunk.rank,
            score=chunk.score,
            stage=chunk.stage,
            attempt=attempt,
        )
        for chunk in chunks
    ]
    all_passages = [*state.get("all_passages", []), *new_passages]
    existing_chunks = state.get("retrieved_chunks", []) if attempt > 1 else []
    merged_chunks = (
        _merge_chunks(existing_chunks, chunks, limit=max(cfg.top_k * 2, len(existing_chunks)))
        if existing_chunks
        else list(chunks)
    )

    return {
        "retrieval_attempt": attempt,
        "retrieved_chunks": merged_chunks,
        "all_passages": all_passages,
        "steps": append_step(
            state,
            node="retrieve",
            input_data={"query": query, "attempt": attempt, "mode": cfg.mode.value},
            output_data={
                "num_chunks": len(chunks),
                "merged_chunks": len(merged_chunks),
                "top_score": chunks[0].score if chunks else 0.0,
            },
            latency_ms=latency_ms,
        ),
    }
