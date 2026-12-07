"""Retrieval orchestration service for `/api/v1/retrieve` and evaluation."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.errors import NotFoundError
from groundrag.schemas.retrieval import RetrievalConfig, RetrieveRequest, RetrieveResponse

if TYPE_CHECKING:
    from groundrag.repositories.index_repo import IndexRepository
    from groundrag.retrieval.dense import DenseRetriever


class RetrievalService:
    """Resolves active collections and runs dense retrieval with timing."""

    def __init__(
        self,
        index_repo: IndexRepository,
        retriever: DenseRetriever,
        *,
        default_dense_model: str,
    ) -> None:
        self._index_repo = index_repo
        self._retriever = retriever
        self._default_dense_model = default_dense_model

    async def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Resolve a ready collection and execute dense vector retrieval."""
        started = time.perf_counter()
        collection = await self._index_repo.get_ready_collection(
            collection_name=request.collection_name,
            dense_model=self._default_dense_model,
        )
        if collection is None and request.collection_name is None:
            collection = await self._index_repo.get_ready_collection()
        if collection is None:
            raise NotFoundError("No ready vector collection available. Run ingestion first.")

        cfg = RetrievalConfig(
            collection_name=collection.name,
            top_k=request.top_k,
            mode=request.mode,
            rerank=request.rerank,
            filters=request.filters,
        )
        timed = await self._retriever.retrieve_timed(request.query, cfg)
        total_ms = max(0, int((time.perf_counter() - started) * 1000))
        return RetrieveResponse(
            results=timed.chunks,
            latency_ms=total_ms,
            embed_latency_ms=timed.embed_latency_ms,
            search_latency_ms=timed.search_latency_ms,
            collection_name=collection.name,
        )
