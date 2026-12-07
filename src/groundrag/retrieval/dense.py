"""Dense vector retriever using Embedder and VectorStore."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import anyio

from groundrag.retrieval.base import TimedRetrievalResult

if TYPE_CHECKING:
    from groundrag.embeddings.base import Embedder
    from groundrag.retrieval.base import VectorStore
    from groundrag.schemas.retrieval import RetrievalConfig, RetrievedChunk


class DenseRetriever:
    """Retrieves top-k chunks by cosine similarity over dense embeddings."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    async def retrieve_timed(self, query: str, cfg: RetrievalConfig) -> TimedRetrievalResult:
        """Embed `query` off the event loop, search vector store, and record timings."""
        embed_start = time.perf_counter()
        query_vector = await anyio.to_thread.run_sync(self._embedder.embed_query, query)
        embed_ms = max(0, int((time.perf_counter() - embed_start) * 1000))

        search_start = time.perf_counter()
        chunks = await self._store.search_dense(
            cfg.collection_name,
            query_vector,
            top_k=cfg.top_k,
            filters=cfg.filters,
        )
        search_ms = max(0, int((time.perf_counter() - search_start) * 1000))
        return TimedRetrievalResult(
            chunks=tuple(chunks),
            embed_latency_ms=embed_ms,
            search_latency_ms=search_ms,
        )

    async def retrieve(self, query: str, cfg: RetrievalConfig) -> list[RetrievedChunk]:
        """Implement `Retriever.retrieve` returning ranked chunks."""
        result = await self.retrieve_timed(query, cfg)
        return list(result.chunks)
