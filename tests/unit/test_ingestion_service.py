"""Unit tests for IngestionService idempotency, provenance, and error handling."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from groundrag.errors import NotFoundError
from groundrag.schemas.ingestion import (
    ChunkingConfigDTO,
    ChunkingStrategy,
    IngestRequest,
    JobStatus,
)
from groundrag.services.ingestion_service import IngestionService
from tests.fakes import InMemoryIngestionRepository

FIXTURES_ROOT = Path("tests/fixtures/docs")


def _fixed_clock() -> datetime:
    return datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


async def test_ingest_fixture_corpus_and_reingest_is_idempotent() -> None:
    repo = InMemoryIngestionRepository()
    service = IngestionService(repo, corpora_root=FIXTURES_ROOT, clock=_fixed_clock)
    req = IngestRequest(
        corpus="pg_sample",
        chunking=ChunkingConfigDTO(
            strategy=ChunkingStrategy.HEADING_AWARE,
            chunk_size_tokens=50,
            overlap_tokens=10,
        ),
    )

    first = await service.ingest_corpus(req)
    assert first.status == JobStatus.COMPLETED
    assert first.counts.docs_seen == 4
    assert first.counts.docs_ingested == 3
    assert first.counts.docs_skipped == 0
    assert first.counts.failures == 1
    assert first.counts.chunks_created > 0
    assert len(first.errors) == 1
    assert first.errors[0].source_uri == "corpus://pg_sample/corrupt.pdf"
    assert first.errors[0].stage == "parse"

    docs_before = len(repo.documents)
    chunks_before = len(repo.chunks)
    assert docs_before == 3

    pdf_chunks = [
        c
        for c in repo.chunks.values()
        if repo.documents[c.document_id].source_uri == "corpus://pg_sample/planner.pdf"
    ]
    assert pdf_chunks
    assert all(c.page_start is not None and c.page_end is not None for c in pdf_chunks)
    assert all(repo.documents[c.document_id].source_uri for c in repo.chunks.values())
    assert any(c.section_path for c in repo.chunks.values())

    second = await service.ingest_corpus(req)
    assert second.status == JobStatus.COMPLETED
    assert second.counts.docs_seen == 4
    assert second.counts.docs_ingested == 0
    assert second.counts.docs_skipped == 3
    assert second.counts.chunks_created == 0
    assert second.counts.failures == 1
    assert len(repo.documents) == docs_before
    assert len(repo.chunks) == chunks_before


async def test_ingestion_service_raises_not_found_for_missing_entities(tmp_path: Path) -> None:
    repo = InMemoryIngestionRepository()
    service = IngestionService(repo, corpora_root=tmp_path, clock=_fixed_clock)

    with pytest.raises(NotFoundError):
        await service.ingest_corpus(IngestRequest(corpus="nonexistent"))
    with pytest.raises(NotFoundError):
        await service.get_job(uuid4())
    with pytest.raises(NotFoundError):
        await service.get_document(uuid4())
    with pytest.raises(NotFoundError):
        await service.get_chunk(uuid4())


async def test_run_job_marks_failed_when_raw_dir_missing(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "broken"
    corpus_dir.mkdir()
    (corpus_dir / "corpus.yaml").write_text("name: broken\nlicense: MIT\n", encoding="utf-8")

    repo = InMemoryIngestionRepository()
    service = IngestionService(repo, corpora_root=tmp_path, clock=_fixed_clock)
    job = await service.ingest_corpus(IngestRequest(corpus="broken"))
    assert job.status == JobStatus.FAILED
    assert job.error is not None
