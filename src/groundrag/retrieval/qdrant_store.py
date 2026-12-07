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

    from groundrag.retrieval.base import ChunkVectorPoint

_log = get_logger(__name__)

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


def _to_retrieved_chunk(point: models.ScoredPoint, rank: int) -> RetrievedChunk:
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
        stage=RetrievalStage.DENSE,
        text=str(payload["text"]),
        document_title=str(payload["title"]),
        section_path=section_path,
        source_uri=str(payload["source_uri"]),
        page_start=int(raw_page_start) if isinstance(raw_page_start, int) else None,
        page_end=int(raw_page_end) if isinstance(raw_page_end, int) else None,
    )


class QdrantVectorStore:
    """Async Qdrant implementation of `VectorStore`."""

    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client

    async def ensure_collection(
        self,
        collection_name: str,
        dim: int,
        *,
        recreate: bool = False,
    ) -> None:
        """Create or recreate a Qdrant collection with cosine vectors and payload indexes."""
        try:
            exists = await self._client.collection_exists(collection_name)
            if exists and recreate:
                await self._client.delete_collection(collection_name)
                exists = False
            if not exists:
                await self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=dim,
                        distance=models.Distance.COSINE,
                    ),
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
                        vector=pt.vector,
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
    ) -> list[RetrievedChunk]:
        """Run dense similarity query with optional payload filters."""
        qdrant_filter = build_qdrant_filter(filters)
        try:
            response = await self._client.query_points(
                collection_name=collection_name,
                query=query_vector,
                query_filter=qdrant_filter,
                limit=top_k,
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

        return [
            _to_retrieved_chunk(pt, rank=idx) for idx, pt in enumerate(response.points, start=1)
        ]
