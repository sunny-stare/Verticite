"""Pydantic schemas and DTOs for M3 embeddings, indexing, and retrieval."""

from datetime import date, datetime
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from groundrag.schemas.ingestion import DocType


class CollectionStatus(StrEnum):
    """Lifecycle status of a Qdrant vector collection."""

    BUILDING = "building"
    READY = "ready"
    STALE = "stale"


class RetrievalMode(StrEnum):
    """Supported retrieval execution modes."""

    DENSE = "dense"
    HYBRID = "hybrid"


class RetrievalStage(StrEnum):
    """Stage producing a retrieved candidate."""

    DENSE = "dense"
    SPARSE = "sparse"
    FUSED = "fused"
    RERANKED = "reranked"


class DateRangeFilter(BaseModel):
    """Inclusive date range filter on `published_at`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gte: date | None = None
    lte: date | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if self.gte is not None and self.lte is not None and self.lte < self.gte:
            msg = "published_at.lte must be >= published_at.gte"
            raise ValueError(msg)
        return self


class RetrievalFilters(BaseModel):
    """Allow-listed metadata filter keys for Qdrant payload filtering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corpus: list[str] | None = None
    doc_type: list[DocType] | None = None
    version_label: list[str] | None = None
    section_path: str | None = None
    published_at: DateRangeFilter | None = None


class RetrievalConfig(BaseModel):
    """Internal retriever configuration passed to `Retriever.retrieve`."""

    model_config = ConfigDict(frozen=True)

    collection_name: str
    top_k: int = Field(default=10, ge=1, le=50)
    k_prefetch: int = Field(default=30, ge=1, le=200)
    mode: RetrievalMode = RetrievalMode.DENSE
    rerank: bool = False
    dense_vector_name: str | None = None
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)


class RetrievedChunk(BaseModel):
    """Scored passage returned by a Retriever."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID
    score: float
    rank: int = Field(ge=1)
    stage: RetrievalStage
    text: str
    document_title: str
    section_path: tuple[str, ...]
    source_uri: str
    page_start: int | None = None
    page_end: int | None = None


class RetrieveRequest(BaseModel):
    """Request body for `POST /api/v1/retrieve`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    k_prefetch: int = Field(default=30, ge=1, le=200)
    mode: RetrievalMode = RetrievalMode.DENSE
    rerank: bool = False
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    collection_name: str | None = None


class RetrieveResponse(BaseModel):
    """Response body for `POST /api/v1/retrieve`."""

    model_config = ConfigDict(frozen=True)

    results: tuple[RetrievedChunk, ...]
    latency_ms: int = Field(ge=0)
    embed_latency_ms: int = Field(ge=0)
    search_latency_ms: int = Field(ge=0)
    collection_name: str


class IndexCollectionDTO(BaseModel):
    """Metadata describing a built Qdrant collection."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    name: str
    chunking_config_id: UUID
    dense_model: str
    dense_dim: int
    sparse_model: str | None = None
    chunk_count: int
    built_at: datetime
    status: CollectionStatus


class ChunkForIndexing(BaseModel):
    """Chunk + document metadata read from PostgreSQL for vector indexing."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID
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
