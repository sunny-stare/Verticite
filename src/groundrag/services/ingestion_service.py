"""Ingestion orchestration service for M2 (parse, chunk, dedupe, provenance)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import anyio

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.ingestion.dedupe import find_chunk_duplicates
from groundrag.ingestion.discover import (
    DiscoveredFile,
    discover_corpus_files,
    load_corpus_manifest,
)
from groundrag.ingestion.pipeline import (
    chunk_parsed_document,
    compute_chunking_config_hash,
    parse_discovered_file,
)
from groundrag.logging import get_logger
from groundrag.schemas.ingestion import (
    ChunkResponse,
    CorpusManifest,
    DocumentDetail,
    DocumentListResponse,
    IngestionCounts,
    IngestionJobResponse,
    IngestRequest,
    JobStatus,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from uuid import UUID

    from groundrag.repositories.ingestion_repo import IngestionRepository

_log = get_logger(__name__)


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


class IngestionService:
    """Coordinates corpus discovery, parsing, chunking, dedup, and persistence."""

    def __init__(
        self,
        repo: IngestionRepository,
        *,
        corpora_root: Path,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._repo = repo
        self._corpora_root = corpora_root
        self._clock = clock

    async def enqueue_ingestion(self, request: IngestRequest) -> tuple[UUID, UUID, CorpusManifest]:
        """Validate corpus manifest, upsert corpus, and create a QUEUED job."""
        corpus_dir = self._corpora_root / request.corpus
        manifest, manifest_hash = load_corpus_manifest(corpus_dir)
        corpus_id = await self._repo.upsert_corpus(manifest, manifest_hash)
        job_id = await self._repo.create_job(
            corpus_id,
            request.model_dump(mode="json"),
            self._clock(),
        )
        return job_id, corpus_id, manifest

    async def run_job(
        self,
        job_id: UUID,
        corpus_id: UUID,
        manifest: CorpusManifest,
        request: IngestRequest,
    ) -> IngestionJobResponse:
        """Execute parsing, chunking, and dedup for a queued job."""
        corpus_dir = self._corpora_root / request.corpus
        await self._repo.mark_job_running(job_id)

        try:
            files = discover_corpus_files(corpus_dir, manifest)
            cfg_hash = compute_chunking_config_hash(request.chunking)
            cfg_id = await self._repo.get_or_create_chunking_config(request.chunking, cfg_hash)
        except Exception as exc:
            _log.error("ingestion_job_failed", job_id=str(job_id), error_type=type(exc).__name__)
            await self._repo.complete_job(
                job_id,
                status=JobStatus.FAILED,
                counts=IngestionCounts(),
                finished_at=self._clock(),
                error=str(exc),
            )
            return await self.get_job(job_id)

        counts = await self._process_files(
            job_id=job_id,
            corpus_id=corpus_id,
            cfg_id=cfg_id,
            manifest=manifest,
            request=request,
            files=files,
        )
        await self._repo.complete_job(
            job_id,
            status=JobStatus.COMPLETED,
            counts=counts,
            finished_at=self._clock(),
        )
        return await self.get_job(job_id)

    async def ingest_corpus(self, request: IngestRequest) -> IngestionJobResponse:
        """Enqueue and execute corpus ingestion end-to-end."""
        job_id, corpus_id, manifest = await self.enqueue_ingestion(request)
        return await self.run_job(job_id, corpus_id, manifest, request)

    async def _process_files(
        self,
        *,
        job_id: UUID,
        corpus_id: UUID,
        cfg_id: UUID,
        manifest: CorpusManifest,
        request: IngestRequest,
        files: list[DiscoveredFile],
    ) -> IngestionCounts:
        docs_ingested = 0
        docs_skipped = 0
        chunks_created = 0
        failures = 0

        for item in files:
            try:
                parsed = await anyio.to_thread.run_sync(
                    parse_discovered_file,
                    item,
                    manifest.version_label,
                )
            except DomainValidationError as exc:
                failures += 1
                _log.warning("ingest_parse_error", source_uri=item.source_uri, code=exc.code)
                await self._repo.add_job_error(
                    job_id,
                    source_uri=item.source_uri,
                    stage="parse",
                    message=exc.detail,
                    created_at=self._clock(),
                )
                continue
            except Exception as exc:
                failures += 1
                _log.warning(
                    "ingest_unexpected_error",
                    source_uri=item.source_uri,
                    error_type=type(exc).__name__,
                )
                await self._repo.add_job_error(
                    job_id,
                    source_uri=item.source_uri,
                    stage="parse",
                    message=f"Unexpected ingestion error: {type(exc).__name__}",
                    created_at=self._clock(),
                )
                continue

            existing_doc_id = await self._repo.document_exists_by_hash(
                corpus_id,
                parsed.content_hash,
            )
            if existing_doc_id is not None and await self._repo.has_chunks_for_config(
                existing_doc_id,
                cfg_id,
            ):
                docs_skipped += 1
                continue

            drafts = await anyio.to_thread.run_sync(
                chunk_parsed_document,
                parsed,
                request.chunking,
            )
            if existing_doc_id is None:
                await self._repo.create_document_with_chunks(
                    corpus_id=corpus_id,
                    chunking_config_id=cfg_id,
                    doc=parsed,
                    drafts=drafts,
                    fetched_at=self._clock(),
                )
            else:
                await self._repo.create_chunks_for_document(
                    document_id=existing_doc_id,
                    chunking_config_id=cfg_id,
                    drafts=drafts,
                )
            docs_ingested += 1
            chunks_created += len(drafts)

        dupes = 0
        if chunks_created > 0:
            candidates = await self._repo.list_corpus_dedupe_candidates(corpus_id, cfg_id)
            dup_map = await anyio.to_thread.run_sync(find_chunk_duplicates, candidates)
            dupes = await self._repo.update_chunk_duplicates(dup_map)

        return IngestionCounts(
            docs_seen=len(files),
            docs_ingested=docs_ingested,
            docs_skipped=docs_skipped,
            chunks_created=chunks_created,
            dupes=dupes,
            failures=failures,
        )

    async def get_job(self, job_id: UUID) -> IngestionJobResponse:
        """Return an ingestion job or raise NotFoundError."""
        job = await self._repo.get_job(job_id)
        if job is None:
            raise NotFoundError(f"Ingestion job '{job_id}' not found.")
        return job

    async def list_documents(
        self,
        *,
        cursor: str | None = None,
        limit: int = 20,
        corpus_name: str | None = None,
    ) -> DocumentListResponse:
        """Return cursor-paginated document summaries."""
        return await self._repo.list_documents(cursor=cursor, limit=limit, corpus_name=corpus_name)

    async def get_document(self, document_id: UUID) -> DocumentDetail:
        """Return document provenance details or raise NotFoundError."""
        doc = await self._repo.get_document(document_id)
        if doc is None:
            raise NotFoundError(f"Document '{document_id}' not found.")
        return doc

    async def get_chunk(self, chunk_id: UUID) -> ChunkResponse:
        """Return chunk text + provenance or raise NotFoundError."""
        chunk = await self._repo.get_chunk(chunk_id)
        if chunk is None:
            raise NotFoundError(f"Chunk '{chunk_id}' not found.")
        return chunk
