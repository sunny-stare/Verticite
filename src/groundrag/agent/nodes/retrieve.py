"""Retrieve node: fetches candidate passages from the configured `Retriever`."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.agent.nodes._common import append_step
from groundrag.agent.state import PassageRecord

if TYPE_CHECKING:
    from groundrag.agent.state import AgentDeps, AgentState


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

    return {
        "retrieval_attempt": attempt,
        "retrieved_chunks": list(chunks),
        "all_passages": all_passages,
        "steps": append_step(
            state,
            node="retrieve",
            input_data={"query": query, "attempt": attempt, "mode": cfg.mode.value},
            output_data={
                "num_chunks": len(chunks),
                "top_score": chunks[0].score if chunks else 0.0,
            },
            latency_ms=latency_ms,
        ),
    }
