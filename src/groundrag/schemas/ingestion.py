"""Pydantic schemas and internal DTOs for M2 ingestion and provenance."""

from datetime import date, datetime
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocType(StrEnum):
    """Supported raw document formats."""

    PDF = "pdf"
    HTML = "html"
    MARKDOWN = "markdown"


class IngestStatus(StrEnum):
    """Lifecycle status of an ingested document."""

    PENDING = "pending"
    PARSED = "parsed"
    INDEXED = "indexed"
    FAILED = "failed"


class JobStatus(StrEnum):
    """Lifecycle status of an ingestion job."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkingStrategy(StrEnum):
    """Supported chunking strategies."""

    RECURSIVE = "recursive"
    HEADING_AWARE = "heading_aware"


class CorpusSourceEntry(BaseModel):
    """Single source URL/topic entry in corpus.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    topic: str = ""


class CorpusTargetCount(BaseModel):
    """Expected document count bounds in corpus.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min: int = Field(default=1, ge=1)
    max: int = Field(default=1000, ge=1)


class CorpusManifest(BaseModel):
    """Validated schema for `corpora/<name>/corpus.yaml`."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    license: str = Field(min_length=1)
    version_label: str | None = None
    fetched_at: date | None = None
    base_url: str = ""
    target_doc_count: CorpusTargetCount = CorpusTargetCount()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    sources: tuple[CorpusSourceEntry, ...] = ()


class SectionSpan(BaseModel):
    """Character span mapping a document slice to its heading hierarchy."""

    model_config = ConfigDict(frozen=True)

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    section_path: tuple[str, ...]


class PageSpan(BaseModel):
    """Character span mapping a document slice to a 1-indexed PDF page."""

    model_config = ConfigDict(frozen=True)

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_number: int = Field(ge=1)


class ParsedDocument(BaseModel):
    """Normalized parser output before chunking."""

    model_config = ConfigDict(frozen=True)

    source_uri: str
    title: str
    doc_type: DocType
    text: str
    content_hash: str
    language: str = "en"
    author: str | None = None
    published_at: date | None = None
    version_label: str | None = None
    sections: tuple[SectionSpan, ...] = ()
    pages: tuple[PageSpan, ...] = ()
    metadata: dict[str, object] = Field(default_factory=dict)


class ChunkingConfigDTO(BaseModel):
    """Validated chunker configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: ChunkingStrategy = ChunkingStrategy.HEADING_AWARE
    chunk_size_tokens: int = Field(default=400, ge=20, le=4096)
    overlap_tokens: int = Field(default=50, ge=0, le=1024)
    params: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_overlap(self) -> Self:
        if self.overlap_tokens >= self.chunk_size_tokens:
            msg = "overlap_tokens must be strictly less than chunk_size_tokens"
            raise ValueError(msg)
        return self


class ChunkDraft(BaseModel):
    """Chunk produced by a Chunker before DB persistence and dedup assignment."""

    model_config = ConfigDict(frozen=True)

    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    text_hash: str
    token_count: int = Field(ge=1)
    section_path: tuple[str, ...] = ()
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)


class IngestRequest(BaseModel):
    """Request body for `POST /api/v1/ingest`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corpus: str = Field(min_length=1, max_length=128)
    chunking: ChunkingConfigDTO = Field(default_factory=ChunkingConfigDTO)
    rebuild: bool = False


class IngestAcceptedResponse(BaseModel):
    """Response body for `POST /api/v1/ingest` (HTTP 202)."""

    model_config = ConfigDict(frozen=True)

    job_id: UUID


class IngestionCounts(BaseModel):
    """Counters stored in `ingestion_jobs.counts`."""

    model_config = ConfigDict(frozen=True)

    docs_seen: int = 0
    docs_ingested: int = 0
    docs_skipped: int = 0
    chunks_created: int = 0
    dupes: int = 0
    failures: int = 0


class IngestionErrorDTO(BaseModel):
    """Serialized per-document failure record."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    source_uri: str
    stage: str
    message: str
    created_at: datetime


class IngestionJobResponse(BaseModel):
    """Response body for `GET /api/v1/ingest/{job_id}`."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    corpus_id: UUID
    status: JobStatus
    counts: IngestionCounts
    error: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    errors: tuple[IngestionErrorDTO, ...] = ()


class DocumentSummary(BaseModel):
    """Document item in `GET /api/v1/documents`."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    corpus_id: UUID
    source_uri: str
    title: str
    doc_type: DocType
    content_hash: str
    language: str
    version_label: str | None = None
    ingest_status: IngestStatus
    fetched_at: datetime


class DocumentDetail(DocumentSummary):
    """Detailed document view for `GET /api/v1/documents/{id}`."""

    model_config = ConfigDict(frozen=True)

    author: str | None = None
    published_at: date | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
    chunk_count: int = 0


class DocumentListResponse(BaseModel):
    """Cursor-paginated list of documents."""

    model_config = ConfigDict(frozen=True)

    items: tuple[DocumentSummary, ...]
    next_cursor: str | None = None


class ChunkResponse(BaseModel):
    """Chunk provenance view for `GET /api/v1/chunks/{id}`."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    document_id: UUID
    source_uri: str
    document_title: str
    chunk_index: int
    text: str
    token_count: int
    section_path: tuple[str, ...]
    page_start: int | None = None
    page_end: int | None = None
    char_start: int
    char_end: int
    is_duplicate_of: UUID | None = None
