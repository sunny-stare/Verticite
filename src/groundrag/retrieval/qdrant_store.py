"""Qdrant vector store adapter (the sole module interacting with Qdrant)."""

from __future__ import annotations

from datetime import UTC, datetime, time
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from groundrag.errors import DependencyUnavailableError, NotFoundError
from groundrag.logging import get_logger
from groundrag.retrieval.filters import build_qdrant_filter, build_section_prefixes
from groundrag.schemas.retrieval import RetrievalFilters, RetrievalStage, RetrievedChunk

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.embeddings.base import SparseVector
    from groundrag.retrieval.base import ChunkVectorPoint

_log = get_logger(__name__)
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

_PAYLOAD_INDEXES: tuple[tuple[str, models.PayloadSchemaType], ...] = (
    ("corpus", models.PayloadSchemaType.KEYWORD),
    ("doc_type", models.PayloadSchemaType.KEYWORD),
    ("version_label", models.PayloadSchemaType.KEYWORD),
    ("section_prefixes", models.PayloadSchemaType.KEYWORD),
    ("published_at", models.PayloadSchemaType.DATETIME),
)


def _point_payload(pt: ChunkVectorPoint) -> dict[str, object]:
    published_iso = (
        datetime.combine(pt.published_at, time.min, tzinfo=UTC).isoformat()
        if pt.published_at is not None
        else None
    )
    return {
        "document_id": str(pt.document_id),
        "corpus": pt.corpus,
        "doc_type": pt.doc_type.value,
        "title": pt.title,
        "source_uri": pt.source_uri,
        "text": pt.text,
        "section_path": list(pt.section_path),
        "section_prefixes": build_section_prefixes(pt.section_path),
        "page_start": pt.page_start,
        "page_end": pt.page_end,
        "published_at": published_iso,
        "version_label": pt.version_label,
    }


def _to_retrieved_chunk(
    point: models.ScoredPoint,
    rank: int,
    *,
    stage: RetrievalStage = RetrievalStage.DENSE,
) -> RetrievedChunk:
    payload = point.payload or {}
    raw_section = payload.get("section_path")
    section_path = tuple(str(item) for item in raw_section) if isinstance(raw_section, list) else ()
    raw_page_start = payload.get("page_start")
    raw_page_end = payload.get("page_end")
    return RetrievedChunk(
        chunk_id=UUID(str(point.id)),
        document_id=UUID(str(payload["document_id"])),
        score=float(point.score),
        rank=rank,
        stage=stage,
        text=str(payload["text"]),
        document_title=str(payload["title"]),
        section_path=section_path,
        source_uri=str(payload["source_uri"]),
        page_start=int(raw_page_start) if isinstance(raw_page_start, int) else None,
        page_end=int(raw_page_end) if isinstance(raw_page_end, int) else None,
    )


def _point_vector(pt: ChunkVectorPoint) -> models.VectorStruct:
    if pt.sparse_vector is None:
        return pt.vector
    return {
        DENSE_VECTOR_NAME: pt.vector,
        SPARSE_VECTOR_NAME: models.SparseVector(
            indices=list(pt.sparse_vector.indices),
            values=list(pt.sparse_vector.values),
        ),
    }


class QdrantVectorStore:
    """Async Qdrant implementation of `VectorStore`."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client

    async def ensure_collection(
        self,
        collection_name: str,
        dim: int,
        *,
        sparse: bool = False,
        recreate: bool = False,
    ) -> None:
        """Create or recreate a Qdrant collection with dense (+ optional sparse) vectors."""
        try:
            exists = await self._client.collection_exists(collection_name)
            if exists and recreate:
                await self._client.delete_collection(collection_name)
                exists = False
            if not exists:
                dense_params = models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                )
                vectors_cfg: models.VectorParams | dict[str, models.VectorParams] = (
                    {DENSE_VECTOR_NAME: dense_params} if sparse else dense_params
                )
                sparse_cfg = (
                    {
                        SPARSE_VECTOR_NAME: models.SparseVectorParams(
                            index=models.SparseIndexParams(on_disk=False),
                            modifier=models.Modifier.IDF,
                        )
                    }
                    if sparse
                    else None
                )
                await self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config=vectors_cfg,
                    sparse_vectors_config=sparse_cfg,
                )
                for field_name, field_schema in _PAYLOAD_INDEXES:
                    await self._client.create_payload_index(
                        collection_name=collection_name,
                        field_name=field_name,
                        field_schema=field_schema,
                    )
        except (UnexpectedResponse, httpx.HTTPError, OSError, TimeoutError) as exc:
            _log.warning("qdrant_ensure_collection_failed", error_type=type(exc).__name__)
            raise DependencyUnavailableError("qdrant") from exc

    async def upsert_chunks(
        self,
        collection_name: str,
        points: Sequence[ChunkVectorPoint],
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert embedded chunk points in deterministic batches."""
        if not points:
            return 0
        try:
            for start in range(0, len(points), batch_size):
                batch = points[start : start + batch_size]
                structs = [
                    models.PointStruct(
                        id=str(pt.chunk_id),
                        vector=_point_vector(pt),
                        payload=_point_payload(pt),
                    )
                    for pt in batch
                ]
                await self._client.upsert(
                    collection_name=collection_name,
                    points=structs,
                    wait=True,
                )
        except (UnexpectedResponse, httpx.HTTPError, OSError, TimeoutError) as exc:
            _log.warning("qdrant_upsert_failed", error_type=type(exc).__name__)
            raise DependencyUnavailableError("qdrant") from exc
        return len(points)

    async def search_dense(
        self,
        collection_name: str,
        query_vector: list[float],
        *,
        top_k: int,
        filters: RetrievalFilters,
        dense_vector_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense similarity query with optional payload filters."""
        qdrant_filter = build_qdrant_filter(filters)
        response = await self._execute_query(
            collection_name=collection_name,
            query=query_vector,
            using=dense_vector_name,
            query_filter=qdrant_filter,
            limit=top_k,
        )
        return [
            _to_retrieved_chunk(pt, rank=idx, stage=RetrievalStage.DENSE)
            for idx, pt in enumerate(response.points, start=1)
        ]

    async def search_hybrid(
        self,
        collection_name: str,
        dense_vector: list[float],
        sparse_vector: SparseVector,
        *,
        top_k: int,
        k_prefetch: int,
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        """Run dense + sparse prefetch fused by Reciprocal Rank Fusion (RRF)."""
        qdrant_filter = build_qdrant_filter(filters)
        prefetch = [
            models.Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                filter=qdrant_filter,
                limit=k_prefetch,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=list(sparse_vector.indices),
                    values=list(sparse_vector.values),
                ),
                using=SPARSE_VECTOR_NAME,
                filter=qdrant_filter,
                limit=k_prefetch,
            ),
        ]
        response = await self._execute_query(
            collection_name=collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=qdrant_filter,
            limit=top_k,
        )
        return [
            _to_retrieved_chunk(pt, rank=idx, stage=RetrievalStage.FUSED)
            for idx, pt in enumerate(response.points, start=1)
        ]

    async def _execute_query(
        self,
        *,
        collection_name: str,
        query: list[float] | models.FusionQuery,
        limit: int,
        query_filter: models.Filter | None = None,
        using: str | None = None,
        prefetch: list[models.Prefetch] | None = None,
    ) -> models.QueryResponse:
        try:
            return await self._client.query_points(
                collection_name=collection_name,
                prefetch=prefetch,
                query=query,
                using=using,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except UnexpectedResponse as exc:
            if exc.status_code == httpx.codes.NOT_FOUND:
                raise NotFoundError(f"Qdrant collection '{collection_name}' not found.") from exc
            _log.warning("qdrant_search_failed", status_code=exc.status_code)
            raise DependencyUnavailableError("qdrant") from exc
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            _log.warning("qdrant_search_failed", error_type=type(exc).__name__)
            raise DependencyUnavailableError("qdrant") from exc
