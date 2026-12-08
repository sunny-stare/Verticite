"""Dense vector retriever using Embedder and VectorStore."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import anyio

from groundrag.errors import DomainValidationError
from groundrag.retrieval.base import TimedRetrievalResult

if TYPE_CHECKING:
    from groundrag.embeddings.base import Embedder
    from groundrag.retrieval.base import VectorStore
    from groundrag.retrieval.rerank import Reranker
    from groundrag.schemas.retrieval import RetrievalConfig, RetrievedChunk


class DenseRetriever:
    """Retrieves top-k chunks by cosine similarity over dense embeddings."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker

    async def retrieve_timed(self, query: str, cfg: RetrievalConfig) -> TimedRetrievalResult:
        """Embed `query` off the event loop, search vector store, and optionally rerank."""
        if cfg.rerank and self._reranker is None:
            raise DomainValidationError("Reranking requested but no reranker is configured.")

        embed_start = time.perf_counter()
        query_vector = await anyio.to_thread.run_sync(self._embedder.embed_query, query)
        embed_ms = max(0, int((time.perf_counter() - embed_start) * 1000))

        candidate_limit = max(cfg.top_k, cfg.k_prefetch) if cfg.rerank else cfg.top_k
        search_start = time.perf_counter()
        chunks = await self._store.search_dense(
            cfg.collection_name,
            query_vector,
            top_k=candidate_limit,
            filters=cfg.filters,
            dense_vector_name=cfg.dense_vector_name,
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
        """Implement `Retriever.retrieve` returning ranked chunks."""
        result = await self.retrieve_timed(query, cfg)
        return list(result.chunks)
