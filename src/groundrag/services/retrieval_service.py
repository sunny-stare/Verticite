"""Retrieval orchestration service for `/api/v1/retrieve` and evaluation."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.retrieval.qdrant_store import DENSE_VECTOR_NAME
from groundrag.schemas.retrieval import (
    RetrievalConfig,
    RetrievalMode,
    RetrieveRequest,
    RetrieveResponse,
)

if TYPE_CHECKING:
    from groundrag.repositories.index_repo import IndexRepository
    from groundrag.retrieval.dense import DenseRetriever
    from groundrag.retrieval.hybrid import HybridRetriever


class RetrievalService:
    """Resolves active collections and runs dense/hybrid retrieval with timing."""

    def __init__(
        self,
        index_repo: IndexRepository,
        retriever: DenseRetriever,
        *,
        hybrid_retriever: HybridRetriever | None = None,
        default_dense_model: str,
    ) -> None:
        self._index_repo = index_repo
        self._retriever = retriever
        self._hybrid_retriever = hybrid_retriever
        self._default_dense_model = default_dense_model

    async def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Resolve a ready collection and execute dense or hybrid retrieval."""
        started = time.perf_counter()
        want_hybrid = request.mode == RetrievalMode.HYBRID
        if want_hybrid and self._hybrid_retriever is None:
            raise DomainValidationError(
                "Hybrid retrieval requested but sparse embedder is not enabled."
            )

        collection = await self._index_repo.get_ready_collection(
            collection_name=request.collection_name,
            dense_model=self._default_dense_model,
            require_sparse=want_hybrid,
        )
        if collection is None and request.collection_name is None:
            collection = await self._index_repo.get_ready_collection(require_sparse=want_hybrid)
        if collection is None:
            raise NotFoundError("No ready vector collection available. Run ingestion first.")

        if want_hybrid and collection.sparse_model is None:
            raise DomainValidationError(
                f"Collection '{collection.name}' does not have sparse vectors for hybrid search."
            )

        cfg = RetrievalConfig(
            collection_name=collection.name,
            top_k=request.top_k,
            k_prefetch=request.k_prefetch,
            mode=request.mode,
            rerank=request.rerank,
            dense_vector_name=DENSE_VECTOR_NAME if collection.sparse_model is not None else None,
            filters=request.filters,
        )
        active = self._hybrid_retriever if want_hybrid else self._retriever
        if active is None:  # pragma: no cover - guarded above
            raise DomainValidationError(
                "Hybrid retrieval requested but sparse embedder is not enabled."
            )
        timed = await active.retrieve_timed(request.query, cfg)
        total_ms = max(0, int((time.perf_counter() - started) * 1000))
        return RetrieveResponse(
            results=timed.chunks,
            latency_ms=total_ms,
            embed_latency_ms=timed.embed_latency_ms,
            search_latency_ms=timed.search_latency_ms,
            collection_name=collection.name,
        )
