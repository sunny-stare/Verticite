"""Retrieval and vector store Protocols and internal DTOs."""

from collections.abc import Sequence
from datetime import date
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from groundrag.schemas.ingestion import DocType
from groundrag.schemas.retrieval import RetrievalConfig, RetrievalFilters, RetrievedChunk


class ChunkVectorPoint(BaseModel):
    """Embedded chunk ready for vector store upsert."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID
    vector: list[float]
    corpus: str
    doc_type: DocType
    title: str
    source_uri: str
    text: str
    section_path: tuple[str, ...]
    page_start: int | None = None
    page_end: int | None = None
    published_at: date | None = None
    version_label: str | None = None


class TimedRetrievalResult(BaseModel):
    """Retrieved chunks paired with embedding and vector search timings."""

    model_config = ConfigDict(frozen=True)

    chunks: tuple[RetrievedChunk, ...]
    embed_latency_ms: int
    search_latency_ms: int


class VectorStore(Protocol):
    """Vector store contract (implemented exclusively by QdrantVectorStore)."""

    async def ensure_collection(
        self,
        collection_name: str,
        dim: int,
        *,
        recreate: bool = False,
    ) -> None:
        """Create or recreate a vector collection with payload indexes."""
        ...

    async def upsert_chunks(
        self,
        collection_name: str,
        points: Sequence[ChunkVectorPoint],
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert embedded chunk points in batches; return point count."""
        ...

    async def search_dense(
        self,
        collection_name: str,
        query_vector: list[float],
        *,
        top_k: int,
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        """Run dense nearest-neighbor search with allow-listed filters."""
        ...


class Retriever(Protocol):
    """Retriever contract per ARCHITECTURE §6.4."""

    async def retrieve(self, query: str, cfg: RetrievalConfig) -> list[RetrievedChunk]:
        """Retrieve ranked passages matching `query` and `cfg`."""
        ...
