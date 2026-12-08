"""Hybrid dense + sparse retriever with Reciprocal Rank Fusion and optional reranking."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import TYPE_CHECKING

import anyio

from groundrag.errors import DomainValidationError
from groundrag.retrieval.base import TimedRetrievalResult
from groundrag.schemas.retrieval import RetrievalStage, RetrievedChunk

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from groundrag.embeddings.base import Embedder, SparseEmbedder
    from groundrag.retrieval.base import VectorStore
    from groundrag.retrieval.rerank import Reranker
    from groundrag.schemas.retrieval import RetrievalConfig


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked candidate lists via Reciprocal Rank Fusion (`sum(1 / (k + rank))`)."""
    if top_k <= 0:
        return []
    scores: dict[UUID, float] = defaultdict(float)
    best_chunk: dict[UUID, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] += 1.0 / (k + rank)
            if chunk.chunk_id not in best_chunk:
                best_chunk[chunk.chunk_id] = chunk

    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], str(item[0])),
    )[:top_k]
    return [
        best_chunk[cid].model_copy(
            update={
                "score": score,
                "rank": idx,
                "stage": RetrievalStage.FUSED,
            }
        )
        for idx, (cid, score) in enumerate(ordered, start=1)
    ]


class HybridRetriever:
    """Retrieves candidates via dense + sparse Qdrant RRF fusion with optional reranking."""

    def __init__(
        self,
        dense_embedder: Embedder,
        sparse_embedder: SparseEmbedder,
        store: VectorStore,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._store = store
        self._reranker = reranker

    async def retrieve_timed(self, query: str, cfg: RetrievalConfig) -> TimedRetrievalResult:
        """Embed dense+sparse query, run Qdrant hybrid RRF search, and optionally rerank."""
        if cfg.rerank and self._reranker is None:
            raise DomainValidationError("Reranking requested but no reranker is configured.")

        embed_start = time.perf_counter()
        dense_vec = await anyio.to_thread.run_sync(self._dense_embedder.embed_query, query)
        sparse_vec = await anyio.to_thread.run_sync(self._sparse_embedder.embed_query, query)
        embed_ms = max(0, int((time.perf_counter() - embed_start) * 1000))

        k_prefetch = max(cfg.k_prefetch, cfg.top_k)
        fused_limit = k_prefetch if cfg.rerank else cfg.top_k

        search_start = time.perf_counter()
        chunks = await self._store.search_hybrid(
            cfg.collection_name,
            dense_vec,
            sparse_vec,
            top_k=fused_limit,
            k_prefetch=k_prefetch,
            filters=cfg.filters,
        )
        if cfg.rerank and self._reranker is not None:
            chunks = await anyio.to_thread.run_sync(
                self._reranker.rerank,
                query,
                chunks,
                cfg.top_k,
            )
        search_ms = max(0, int((time.perf_counter() - search_start) * 1000))
        return TimedRetrievalResult(
            chunks=tuple(chunks),
            embed_latency_ms=embed_ms,
            search_latency_ms=search_ms,
        )

    async def retrieve(self, query: str, cfg: RetrievalConfig) -> list[RetrievedChunk]:
        """Implement `Retriever.retrieve` returning fused/reranked chunks."""
        result = await self.retrieve_timed(query, cfg)
        return list(result.chunks)
