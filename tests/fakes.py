"""In-memory test fakes for repositories and services."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from groundrag.ingestion.dedupe import DedupeCandidate
from groundrag.schemas.ingestion import (
    ChunkDraft,
    ChunkingConfigDTO,
    ChunkResponse,
    CorpusManifest,
    DocType,
    DocumentDetail,
    DocumentListResponse,
    DocumentSummary,
    IngestionCounts,
    IngestionErrorDTO,
    IngestionJobResponse,
    IngestStatus,
    JobStatus,
    ParsedDocument,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass
class _StoredCorpus:
    id: UUID
    manifest: CorpusManifest
    manifest_hash: str


@dataclass
class _StoredDoc:
    id: UUID
    corpus_id: UUID
    source_uri: str
    title: str
    doc_type: DocType
    content_hash: str
    language: str
    author: str | None
    published_at: date | None
    fetched_at: datetime
    version_label: str | None
    metadata: dict[str, object]
    ingest_status: IngestStatus
    created_at: datetime


@dataclass
class _StoredChunk:
    id: UUID
    document_id: UUID
    chunking_config_id: UUID
    chunk_index: int
    text: str
    text_hash: str
    token_count: int
    section_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    char_start: int
    char_end: int
    is_duplicate_of: UUID | None = None


@dataclass
class _StoredJob:
    id: UUID
    corpus_id: UUID
    status: JobStatus
    params: dict[str, object]
    counts: IngestionCounts
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    errors: list[IngestionErrorDTO] = field(default_factory=list)


class InMemoryIngestionRepository:
    """In-memory implementation of `IngestionRepository` for unit tests."""

    def __init__(self) -> None:
        self.corpora: dict[str, _StoredCorpus] = {}
        self.chunking_configs: dict[str, UUID] = {}
        self.documents: dict[UUID, _StoredDoc] = {}
        self.chunks: dict[UUID, _StoredChunk] = {}
        self.jobs: dict[UUID, _StoredJob] = {}

    async def upsert_corpus(self, manifest: CorpusManifest, manifest_hash: str) -> UUID:
        existing = self.corpora.get(manifest.name)
        if existing is not None:
            existing.manifest = manifest
            existing.manifest_hash = manifest_hash
            return existing.id
        cid = uuid4()
        self.corpora[manifest.name] = _StoredCorpus(
            id=cid,
            manifest=manifest,
            manifest_hash=manifest_hash,
        )
        return cid

    async def get_or_create_chunking_config(
        self,
        cfg: ChunkingConfigDTO,
        config_hash: str,
    ) -> UUID:
        existing = self.chunking_configs.get(config_hash)
        if existing is not None:
            return existing
        cid = uuid4()
        self.chunking_configs[config_hash] = cid
        return cid

    async def create_job(
        self,
        corpus_id: UUID,
        params: dict[str, object],
        started_at: datetime,
    ) -> UUID:
        jid = uuid4()
        self.jobs[jid] = _StoredJob(
            id=jid,
            corpus_id=corpus_id,
            status=JobStatus.QUEUED,
            params=params,
            counts=IngestionCounts(),
            started_at=started_at,
        )
        return jid

    async def mark_job_running(self, job_id: UUID) -> None:
        self.jobs[job_id].status = JobStatus.RUNNING

    async def complete_job(
        self,
        job_id: UUID,
        *,
        status: JobStatus,
        counts: IngestionCounts,
        finished_at: datetime,
        error: str | None = None,
    ) -> None:
        job = self.jobs[job_id]
        job.status = status
        job.counts = counts
        job.finished_at = finished_at
        job.error = error

    async def add_job_error(
        self,
        job_id: UUID,
        *,
        source_uri: str,
        stage: str,
        message: str,
        created_at: datetime,
    ) -> None:
        self.jobs[job_id].errors.append(
            IngestionErrorDTO(
                id=uuid4(),
                source_uri=source_uri,
                stage=stage,
                message=message,
                created_at=created_at,
            )
        )

    async def document_exists_by_hash(self, corpus_id: UUID, content_hash: str) -> UUID | None:
        for doc in self.documents.values():
            if doc.corpus_id == corpus_id and doc.content_hash == content_hash:
                return doc.id
        return None

    async def has_chunks_for_config(self, document_id: UUID, chunking_config_id: UUID) -> bool:
        return any(
            c.document_id == document_id and c.chunking_config_id == chunking_config_id
            for c in self.chunks.values()
        )

    async def create_document_with_chunks(
        self,
        *,
        corpus_id: UUID,
        chunking_config_id: UUID,
        doc: ParsedDocument,
        drafts: Sequence[ChunkDraft],
        fetched_at: datetime,
    ) -> UUID:
        doc_id = uuid4()
        self.documents[doc_id] = _StoredDoc(
            id=doc_id,
            corpus_id=corpus_id,
            source_uri=doc.source_uri,
            title=doc.title,
            doc_type=doc.doc_type,
            content_hash=doc.content_hash,
            language=doc.language,
            author=doc.author,
            published_at=doc.published_at,
            fetched_at=fetched_at,
            version_label=doc.version_label,
            metadata=dict(doc.metadata),
            ingest_status=IngestStatus.PARSED,
            created_at=datetime.now(tz=UTC),
        )
        await self.create_chunks_for_document(
            document_id=doc_id,
            chunking_config_id=chunking_config_id,
            drafts=drafts,
        )
        return doc_id

    async def create_chunks_for_document(
        self,
        *,
        document_id: UUID,
        chunking_config_id: UUID,
        drafts: Sequence[ChunkDraft],
    ) -> None:
        for d in drafts:
            cid = uuid4()
            self.chunks[cid] = _StoredChunk(
                id=cid,
                document_id=document_id,
                chunking_config_id=chunking_config_id,
                chunk_index=d.chunk_index,
                text=d.text,
                text_hash=d.text_hash,
                token_count=d.token_count,
                section_path=d.section_path,
                page_start=d.page_start,
                page_end=d.page_end,
                char_start=d.char_start,
                char_end=d.char_end,
            )

    async def list_corpus_dedupe_candidates(
        self,
        corpus_id: UUID,
        chunking_config_id: UUID,
    ) -> list[DedupeCandidate]:
        rows = [
            (self.documents[c.document_id].source_uri, c)
            for c in self.chunks.values()
            if self.documents[c.document_id].corpus_id == corpus_id
            and c.chunking_config_id == chunking_config_id
        ]
        rows.sort(key=lambda pair: (pair[0], pair[1].chunk_index))
        return [DedupeCandidate(chunk_id=c.id, text=c.text, text_hash=c.text_hash) for _, c in rows]

    async def update_chunk_duplicates(self, mapping: Mapping[UUID, UUID]) -> int:
        updated = 0
        for cid, canon_id in mapping.items():
            chunk = self.chunks.get(cid)
            if chunk is not None and chunk.is_duplicate_of is None:
                chunk.is_duplicate_of = canon_id
                updated += 1
        return updated

    async def get_job(self, job_id: UUID) -> IngestionJobResponse | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        return IngestionJobResponse(
            id=job.id,
            corpus_id=job.corpus_id,
            status=job.status,
            counts=job.counts,
            error=job.error,
            started_at=job.started_at,
            finished_at=job.finished_at,
            errors=tuple(job.errors),
        )

    async def list_documents(
        self,
        *,
        cursor: str | None,
        limit: int,
        corpus_name: str | None = None,
    ) -> DocumentListResponse:
        docs = sorted(
            self.documents.values(),
            key=lambda d: (d.created_at, str(d.id)),
            reverse=True,
        )
        if corpus_name is not None:
            corpus = self.corpora.get(corpus_name)
            docs = [d for d in docs if corpus is not None and d.corpus_id == corpus.id]
        start = int(cursor) if cursor is not None and cursor.isdigit() else 0
        page = docs[start : start + limit]
        next_cursor = str(start + limit) if start + limit < len(docs) else None
        items = tuple(
            DocumentSummary(
                id=d.id,
                corpus_id=d.corpus_id,
                source_uri=d.source_uri,
                title=d.title,
                doc_type=d.doc_type,
                content_hash=d.content_hash,
                language=d.language,
                version_label=d.version_label,
                ingest_status=d.ingest_status,
                fetched_at=d.fetched_at,
            )
            for d in page
        )
        return DocumentListResponse(items=items, next_cursor=next_cursor)

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        d = self.documents.get(document_id)
        if d is None:
            return None
        chunk_count = sum(1 for c in self.chunks.values() if c.document_id == document_id)
        return DocumentDetail(
            id=d.id,
            corpus_id=d.corpus_id,
            source_uri=d.source_uri,
            title=d.title,
            doc_type=d.doc_type,
            content_hash=d.content_hash,
            language=d.language,
            version_label=d.version_label,
            ingest_status=d.ingest_status,
            fetched_at=d.fetched_at,
            author=d.author,
            published_at=d.published_at,
            metadata=d.metadata,
            chunk_count=chunk_count,
        )

    async def get_chunk(self, chunk_id: UUID) -> ChunkResponse | None:
        c = self.chunks.get(chunk_id)
        if c is None:
            return None
        doc = self.documents[c.document_id]
        return ChunkResponse(
            id=c.id,
            document_id=c.document_id,
            source_uri=doc.source_uri,
            document_title=doc.title,
            chunk_index=c.chunk_index,
            text=c.text,
            token_count=c.token_count,
            section_path=c.section_path,
            page_start=c.page_start,
            page_end=c.page_end,
            char_start=c.char_start,
            char_end=c.char_end,
            is_duplicate_of=c.is_duplicate_of,
        )
