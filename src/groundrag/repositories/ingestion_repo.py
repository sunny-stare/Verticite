"""Repository protocol and SQLAlchemy async implementation for M2 ingestion."""

from __future__ import annotations

import base64
from datetime import datetime
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from sqlalchemy import func, or_, select, tuple_, update

from groundrag.db.models.ingestion import (
    Chunk,
    ChunkingConfig,
    Corpus,
    Document,
    IngestionError,
    IngestionJob,
)
from groundrag.ingestion.dedupe import DedupeCandidate
from groundrag.schemas.ingestion import (
    ChunkDraft,
    ChunkingConfigDTO,
    ChunkResponse,
    CorpusManifest,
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

    from sqlalchemy.ext.asyncio import AsyncSession


class IngestionRepository(Protocol):
    """Persistence contract for corpus ingestion, provenance, and jobs."""

    async def upsert_corpus(self, manifest: CorpusManifest, manifest_hash: str) -> UUID:
        """Create or update a corpus row by name and return its UUID."""
        ...

    async def get_or_create_chunking_config(
        self,
        cfg: ChunkingConfigDTO,
        config_hash: str,
    ) -> UUID:
        """Return existing chunking_configs UUID by config_hash or insert a new row."""
        ...

    async def create_job(
        self,
        corpus_id: UUID,
        params: dict[str, object],
        started_at: datetime,
    ) -> UUID:
        """Create an ingestion job in QUEUED state."""
        ...

    async def mark_job_running(self, job_id: UUID) -> None:
        """Transition an ingestion job to RUNNING."""
        ...

    async def complete_job(
        self,
        job_id: UUID,
        *,
        status: JobStatus,
        counts: IngestionCounts,
        finished_at: datetime,
        error: str | None = None,
    ) -> None:
        """Finalize an ingestion job with counts and terminal status."""
        ...

    async def add_job_error(
        self,
        job_id: UUID,
        *,
        source_uri: str,
        stage: str,
        message: str,
        created_at: datetime,
    ) -> None:
        """Record a per-document failure in ingestion_errors."""
        ...

    async def document_exists_by_hash(self, corpus_id: UUID, content_hash: str) -> UUID | None:
        """Return existing document UUID matching `(corpus_id, content_hash)` if present."""
        ...

    async def has_chunks_for_config(self, document_id: UUID, chunking_config_id: UUID) -> bool:
        """Return True if chunks already exist for `(document_id, chunking_config_id)`."""
        ...

    async def create_document_with_chunks(
        self,
        *,
        corpus_id: UUID,
        chunking_config_id: UUID,
        doc: ParsedDocument,
        drafts: Sequence[ChunkDraft],
        fetched_at: datetime,
    ) -> UUID:
        """Persist a new Document and its Chunk rows atomically."""
        ...

    async def create_chunks_for_document(
        self,
        *,
        document_id: UUID,
        chunking_config_id: UUID,
        drafts: Sequence[ChunkDraft],
    ) -> None:
        """Persist Chunk rows for an existing Document under a new chunking config."""
        ...

    async def list_corpus_dedupe_candidates(
        self,
        corpus_id: UUID,
        chunking_config_id: UUID,
    ) -> list[DedupeCandidate]:
        """Return deterministic chunk candidates for corpus-wide deduplication."""
        ...

    async def update_chunk_duplicates(self, mapping: Mapping[UUID, UUID]) -> int:
        """Set `is_duplicate_of` for newly detected duplicates; return rows updated."""
        ...

    async def get_job(self, job_id: UUID) -> IngestionJobResponse | None:
        """Fetch an ingestion job and its errors."""
        ...

    async def list_documents(
        self,
        *,
        cursor: str | None,
        limit: int,
        corpus_name: str | None = None,
    ) -> DocumentListResponse:
        """Return cursor-paginated documents ordered newest first."""
        ...

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        """Fetch document provenance details and chunk count."""
        ...

    async def get_chunk(self, chunk_id: UUID) -> ChunkResponse | None:
        """Fetch a single chunk with document provenance."""
        ...


def _encode_cursor(created_at: datetime, doc_id: UUID) -> str:
    raw = f"{created_at.isoformat()}|{doc_id}"
    return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, UUID] | None:
    try:
        decoded = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        ts_raw, id_raw = decoded.split("|", maxsplit=1)
        return datetime.fromisoformat(ts_raw), UUID(id_raw)
    except (ValueError, UnicodeDecodeError):
        return None


class SqlAlchemyIngestionRepository:
    """Async PostgreSQL implementation of `IngestionRepository`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_corpus(self, manifest: CorpusManifest, manifest_hash: str) -> UUID:
        """Create or update a corpus row by name and return its UUID."""
        stmt = select(Corpus).where(Corpus.name == manifest.name)
        existing = (await self._session.execute(stmt)).scalar_one_or_none()
        if existing is not None:
            existing.description = manifest.description
            existing.license = manifest.license
            existing.manifest_hash = manifest_hash
            await self._session.flush()
            return existing.id

        corpus = Corpus(
            name=manifest.name,
            description=manifest.description,
            license=manifest.license,
            manifest_hash=manifest_hash,
        )
        self._session.add(corpus)
        await self._session.flush()
        return corpus.id

    async def get_or_create_chunking_config(
        self,
        cfg: ChunkingConfigDTO,
        config_hash: str,
    ) -> UUID:
        """Return existing chunking_configs UUID by config_hash or insert a new row."""
        stmt = select(ChunkingConfig).where(ChunkingConfig.config_hash == config_hash)
        existing = (await self._session.execute(stmt)).scalar_one_or_none()
        if existing is not None:
            return existing.id

        row = ChunkingConfig(
            strategy=cfg.strategy.value,
            chunk_size_tokens=cfg.chunk_size_tokens,
            overlap_tokens=cfg.overlap_tokens,
            params=dict(cfg.params),
            config_hash=config_hash,
        )
        self._session.add(row)
        await self._session.flush()
        return row.id

    async def create_job(
        self,
        corpus_id: UUID,
        params: dict[str, object],
        started_at: datetime,
    ) -> UUID:
        """Create an ingestion job in QUEUED state."""
        job = IngestionJob(
            corpus_id=corpus_id,
            status=JobStatus.QUEUED,
            params=params,
            counts=IngestionCounts().model_dump(mode="json"),
            started_at=started_at,
        )
        self._session.add(job)
        await self._session.flush()
        return job.id

    async def mark_job_running(self, job_id: UUID) -> None:
        """Transition an ingestion job to RUNNING."""
        stmt = (
            update(IngestionJob).where(IngestionJob.id == job_id).values(status=JobStatus.RUNNING)
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def complete_job(
        self,
        job_id: UUID,
        *,
        status: JobStatus,
        counts: IngestionCounts,
        finished_at: datetime,
        error: str | None = None,
    ) -> None:
        """Finalize an ingestion job with counts and terminal status."""
        stmt = (
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(
                status=status,
                counts=counts.model_dump(mode="json"),
                finished_at=finished_at,
                error=error,
            )
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def add_job_error(
        self,
        job_id: UUID,
        *,
        source_uri: str,
        stage: str,
        message: str,
        created_at: datetime,
    ) -> None:
        """Record a per-document failure in ingestion_errors."""
        err = IngestionError(
            job_id=job_id,
            source_uri=source_uri,
            stage=stage,
            message=message,
            created_at=created_at,
        )
        self._session.add(err)
        await self._session.flush()

    async def document_exists_by_hash(self, corpus_id: UUID, content_hash: str) -> UUID | None:
        """Return existing document UUID matching `(corpus_id, content_hash)` if present."""
        stmt = select(Document.id).where(
            Document.corpus_id == corpus_id,
            Document.content_hash == content_hash,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def has_chunks_for_config(self, document_id: UUID, chunking_config_id: UUID) -> bool:
        """Return True if chunks already exist for `(document_id, chunking_config_id)`."""
        stmt = (
            select(Chunk.id)
            .where(
                Chunk.document_id == document_id,
                Chunk.chunking_config_id == chunking_config_id,
            )
            .limit(1)
        )
        return (await self._session.execute(stmt)).scalar_one_or_none() is not None

    async def create_document_with_chunks(
        self,
        *,
        corpus_id: UUID,
        chunking_config_id: UUID,
        doc: ParsedDocument,
        drafts: Sequence[ChunkDraft],
        fetched_at: datetime,
    ) -> UUID:
        """Persist a new Document and its Chunk rows atomically."""
        doc_row = Document(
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
            doc_metadata=dict(doc.metadata),
            ingest_status=IngestStatus.PARSED,
        )
        self._session.add(doc_row)
        await self._session.flush()
        await self.create_chunks_for_document(
            document_id=doc_row.id,
            chunking_config_id=chunking_config_id,
            drafts=drafts,
        )
        return doc_row.id

    async def create_chunks_for_document(
        self,
        *,
        document_id: UUID,
        chunking_config_id: UUID,
        drafts: Sequence[ChunkDraft],
    ) -> None:
        """Persist Chunk rows for an existing Document under a new chunking config."""
        for draft in drafts:
            self._session.add(
                Chunk(
                    document_id=document_id,
                    chunking_config_id=chunking_config_id,
                    chunk_index=draft.chunk_index,
                    text=draft.text,
                    text_hash=draft.text_hash,
                    token_count=draft.token_count,
                    section_path=list(draft.section_path),
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    char_start=draft.char_start,
                    char_end=draft.char_end,
                )
            )
        await self._session.flush()

    async def list_corpus_dedupe_candidates(
        self,
        corpus_id: UUID,
        chunking_config_id: UUID,
    ) -> list[DedupeCandidate]:
        """Return deterministic chunk candidates for corpus-wide deduplication."""
        stmt = (
            select(Chunk.id, Chunk.text, Chunk.text_hash)
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Document.corpus_id == corpus_id,
                Chunk.chunking_config_id == chunking_config_id,
            )
            .order_by(Document.source_uri.asc(), Chunk.chunk_index.asc())
        )
        rows = (await self._session.execute(stmt)).all()
        return [DedupeCandidate(chunk_id=r[0], text=r[1], text_hash=r[2]) for r in rows]

    async def update_chunk_duplicates(self, mapping: Mapping[UUID, UUID]) -> int:
        """Set `is_duplicate_of` for newly detected duplicates; return rows updated."""
        if not mapping:
            return 0
        updated = 0
        for chunk_id, canonical_id in mapping.items():
            stmt = (
                update(Chunk)
                .where(Chunk.id == chunk_id, Chunk.is_duplicate_of.is_(None))
                .values(is_duplicate_of=canonical_id)
            )
            res = await self._session.execute(stmt)
            if res.rowcount:  # type: ignore[attr-defined]  # CursorResult.rowcount exists at runtime
                updated += int(res.rowcount)  # type: ignore[attr-defined]
        await self._session.flush()
        return updated

    async def get_job(self, job_id: UUID) -> IngestionJobResponse | None:
        """Fetch an ingestion job and its errors."""
        job_stmt = select(IngestionJob).where(IngestionJob.id == job_id)
        job = (await self._session.execute(job_stmt)).scalar_one_or_none()
        if job is None:
            return None

        err_stmt = (
            select(IngestionError)
            .where(IngestionError.job_id == job_id)
            .order_by(IngestionError.created_at.asc())
        )
        err_rows = (await self._session.execute(err_stmt)).scalars().all()
        errors = tuple(
            IngestionErrorDTO(
                id=e.id,
                source_uri=e.source_uri,
                stage=e.stage,
                message=e.message,
                created_at=e.created_at,
            )
            for e in err_rows
        )
        return IngestionJobResponse(
            id=job.id,
            corpus_id=job.corpus_id,
            status=job.status,
            counts=IngestionCounts.model_validate(job.counts),
            error=job.error,
            started_at=job.started_at,
            finished_at=job.finished_at,
            errors=errors,
        )

    async def list_documents(
        self,
        *,
        cursor: str | None,
        limit: int,
        corpus_name: str | None = None,
    ) -> DocumentListResponse:
        """Return cursor-paginated documents ordered newest first."""
        stmt = select(Document).order_by(Document.created_at.desc(), Document.id.desc())
        if corpus_name is not None:
            stmt = stmt.join(Corpus, Document.corpus_id == Corpus.id).where(
                Corpus.name == corpus_name
            )
        if cursor is not None:
            parsed = _decode_cursor(cursor)
            if parsed is not None:
                cursor_ts, cursor_id = parsed
                stmt = stmt.where(
                    or_(
                        tuple_(Document.created_at, Document.id) < tuple_(cursor_ts, cursor_id),
                    )
                )

        rows = (await self._session.execute(stmt.limit(limit + 1))).scalars().all()
        has_more = len(rows) > limit
        page_rows = rows[:limit]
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
            for d in page_rows
        )
        next_cursor = (
            _encode_cursor(page_rows[-1].created_at, page_rows[-1].id)
            if has_more and page_rows
            else None
        )
        return DocumentListResponse(items=items, next_cursor=next_cursor)

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        """Fetch document provenance details and chunk count."""
        doc_stmt = select(Document).where(Document.id == document_id)
        doc = (await self._session.execute(doc_stmt)).scalar_one_or_none()
        if doc is None:
            return None
        cnt_stmt = select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
        chunk_count = int((await self._session.execute(cnt_stmt)).scalar_one())
        return DocumentDetail(
            id=doc.id,
            corpus_id=doc.corpus_id,
            source_uri=doc.source_uri,
            title=doc.title,
            doc_type=doc.doc_type,
            content_hash=doc.content_hash,
            language=doc.language,
            version_label=doc.version_label,
            ingest_status=doc.ingest_status,
            fetched_at=doc.fetched_at,
            author=doc.author,
            published_at=doc.published_at,
            metadata=doc.doc_metadata,
            chunk_count=chunk_count,
        )

    async def get_chunk(self, chunk_id: UUID) -> ChunkResponse | None:
        """Fetch a single chunk with document provenance."""
        stmt = (
            select(Chunk, Document.source_uri, Document.title)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id == chunk_id)
        )
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return None
        chunk, source_uri, doc_title = row
        return ChunkResponse(
            id=chunk.id,
            document_id=chunk.document_id,
            source_uri=source_uri,
            document_title=doc_title,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            token_count=chunk.token_count,
            section_path=tuple(chunk.section_path),
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            is_duplicate_of=chunk.is_duplicate_of,
        )
