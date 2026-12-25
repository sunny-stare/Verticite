"""Unit tests for the standalone ingestion & indexing worker (`groundrag.worker`)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from groundrag import worker
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.schemas.ingestion import (
    IngestionCounts,
    IngestionJobResponse,
    IngestRequest,
    JobStatus,
)
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from tests.fakes import InMemoryVectorStore

if TYPE_CHECKING:
    from uuid import UUID


class _FakeResult:
    def __init__(self, row: object | None) -> None:
        self._row = row

    def scalar_one_or_none(self) -> object | None:
        return self._row


class _FakeSession:
    def __init__(self, row: object | None = None) -> None:
        self._row = row
        self.flushed = False
        self.committed = False
        self.rolled_back = False

    async def __aenter__(self) -> _FakeSession:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def execute(self, _stmt: object) -> _FakeResult:
        return _FakeResult(self._row)

    async def flush(self) -> None:
        self.flushed = True

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True


class _FakeSessionFactory:
    def __init__(self, sessions: list[_FakeSession]) -> None:
        self._sessions = list(sessions)

    def __call__(self) -> _FakeSession:
        return self._sessions.pop(0)


async def test_claim_next_queued_job_empty_and_claimed() -> None:
    empty_session = _FakeSession(row=None)
    assert await worker.claim_next_queued_job(empty_session) is None  # type: ignore[arg-type]

    job_id = uuid4()
    corpus_id = uuid4()
    row = SimpleNamespace(
        id=job_id,
        corpus_id=corpus_id,
        status=JobStatus.QUEUED,
        params={"corpus": "pg_sample"},
    )
    session = _FakeSession(row=row)
    claimed = await worker.claim_next_queued_job(session)  # type: ignore[arg-type]
    assert claimed is not None
    assert claimed[0] == job_id
    assert claimed[1] == corpus_id
    assert claimed[2] == IngestRequest(corpus="pg_sample")
    assert row.status == JobStatus.RUNNING
    assert session.flushed is True


async def test_process_one_job_returns_false_when_queue_empty() -> None:
    claim_sess = _FakeSession(row=None)
    did_work = await worker.process_one_job(
        session_factory=_FakeSessionFactory([claim_sess]),  # type: ignore[arg-type]
        corpora_root=Path("tests/fixtures/docs"),
        embedder=FakeEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        vector_store=InMemoryVectorStore(),
    )
    assert did_work is False
    assert claim_sess.committed is True


async def test_process_one_job_ingests_and_indexes_on_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = uuid4()
    corpus_id = uuid4()
    row = SimpleNamespace(
        id=job_id,
        corpus_id=corpus_id,
        status=JobStatus.QUEUED,
        params={"corpus": "pg_sample"},
    )
    claim_sess = _FakeSession(row=row)
    work_sess = _FakeSession()
    indexed_calls: list[str] = []

    async def _fake_run_job(
        self: object,
        _jid: UUID,
        _cid: UUID,
        _manifest: object,
        _req: IngestRequest,
    ) -> IngestionJobResponse:
        _ = self
        return IngestionJobResponse(
            id=job_id,
            corpus_id=corpus_id,
            status=JobStatus.COMPLETED,
            counts=IngestionCounts(docs_seen=1, docs_ingested=1),
            started_at=datetime.now(tz=UTC),
        )

    async def _fake_index_corpus(
        self: object,
        corpus: str,
        _chunking: object,
        *,
        rebuild: bool = False,
    ) -> None:
        _ = self, rebuild
        indexed_calls.append(corpus)

    monkeypatch.setattr(worker, "load_corpus_manifest", lambda _p: (object(), "hash"))
    monkeypatch.setattr(IngestionService, "run_job", _fake_run_job)
    monkeypatch.setattr(IndexingService, "index_corpus", _fake_index_corpus)

    did_work = await worker.process_one_job(
        session_factory=_FakeSessionFactory([claim_sess, work_sess]),  # type: ignore[arg-type]
        corpora_root=Path("tests/fixtures/docs"),
        embedder=FakeEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        vector_store=InMemoryVectorStore(),
    )
    assert did_work is True
    assert indexed_calls == ["pg_sample"]
    assert work_sess.committed is True


async def test_process_one_job_skips_indexing_when_job_not_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = uuid4()
    corpus_id = uuid4()
    row = SimpleNamespace(
        id=job_id,
        corpus_id=corpus_id,
        status=JobStatus.QUEUED,
        params={"corpus": "pg_sample"},
    )
    claim_sess = _FakeSession(row=row)
    work_sess = _FakeSession()
    indexed_calls: list[str] = []

    async def _fake_run_job(
        self: object,
        _jid: UUID,
        _cid: UUID,
        _manifest: object,
        _req: IngestRequest,
    ) -> IngestionJobResponse:
        _ = self
        return IngestionJobResponse(
            id=job_id,
            corpus_id=corpus_id,
            status=JobStatus.FAILED,
            counts=IngestionCounts(docs_seen=1, failures=1),
            started_at=datetime.now(tz=UTC),
        )

    async def _fake_index_corpus(
        self: object,
        corpus: str,
        _chunking: object,
        *,
        rebuild: bool = False,
    ) -> None:
        _ = self, rebuild
        indexed_calls.append(corpus)

    monkeypatch.setattr(worker, "load_corpus_manifest", lambda _p: (object(), "hash"))
    monkeypatch.setattr(IngestionService, "run_job", _fake_run_job)
    monkeypatch.setattr(IndexingService, "index_corpus", _fake_index_corpus)

    did_work = await worker.process_one_job(
        session_factory=_FakeSessionFactory([claim_sess, work_sess]),  # type: ignore[arg-type]
        corpora_root=Path("tests/fixtures/docs"),
        embedder=FakeEmbedder(),
        sparse_embedder=None,
        vector_store=InMemoryVectorStore(),
    )
    assert did_work is True
    assert indexed_calls == []
    assert work_sess.committed is True


async def test_process_one_job_marks_failed_and_reraises_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = uuid4()
    row = SimpleNamespace(
        id=job_id,
        corpus_id=uuid4(),
        status=JobStatus.QUEUED,
        params={"corpus": "pg_sample"},
    )
    claim_sess = _FakeSession(row=row)
    work_sess = _FakeSession()
    completed_statuses: list[tuple[UUID, JobStatus, str | None]] = []

    def _sync_boom(_p: Path) -> object:
        raise RuntimeError("manifest corrupt")

    async def _fake_complete_job(
        self: object,
        jid: UUID,
        *,
        status: JobStatus,
        counts: IngestionCounts,
        finished_at: object,
        error: str | None = None,
    ) -> None:
        _ = self, counts, finished_at
        completed_statuses.append((jid, status, error))

    monkeypatch.setattr(worker, "load_corpus_manifest", _sync_boom)
    monkeypatch.setattr(SqlAlchemyIngestionRepository, "complete_job", _fake_complete_job)

    with pytest.raises(RuntimeError, match="manifest corrupt"):
        await worker.process_one_job(
            session_factory=_FakeSessionFactory([claim_sess, work_sess]),  # type: ignore[arg-type]
            corpora_root=Path("tests/fixtures/docs"),
            embedder=FakeEmbedder(),
            sparse_embedder=None,
            vector_store=InMemoryVectorStore(),
        )
    assert work_sess.rolled_back is True
    assert work_sess.committed is True
    assert len(completed_statuses) == 1
    assert completed_statuses[0][0] == job_id
    assert completed_statuses[0][1] == JobStatus.FAILED
    assert completed_statuses[0][2] == "RuntimeError: manifest corrupt"


async def test_run_worker_polls_and_shuts_down_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = {"qdrant": False, "engine": False}
    poll_count = 0

    class _FakeEngine:
        async def dispose(self) -> None:
            closed["engine"] = True

    class _FakeQdrant:
        async def close(self) -> None:
            closed["qdrant"] = True

    original_event = asyncio.Event

    class _StopAfterOneEvent(original_event):  # type: ignore[valid-type,misc]
        def __init__(self) -> None:
            super().__init__()
            self._checks = 0

        def is_set(self) -> bool:
            self._checks += 1
            return self._checks > 1 or super().is_set()

    async def _fake_process_one_job(**_kwargs: object) -> bool:
        nonlocal poll_count
        poll_count += 1
        raise RuntimeError("transient poll failure")

    monkeypatch.setattr(worker, "create_engine", lambda _url: _FakeEngine())
    monkeypatch.setattr(worker, "create_session_factory", lambda _eng: object())
    monkeypatch.setattr(worker, "AsyncQdrantClient", lambda **_kw: _FakeQdrant())
    monkeypatch.setattr(worker, "QdrantVectorStore", lambda _cli: InMemoryVectorStore())
    monkeypatch.setattr(asyncio, "Event", _StopAfterOneEvent)
    monkeypatch.setattr(worker, "process_one_job", _fake_process_one_job)

    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        embedding_model="fake",
        sparse_embedding_model="fake",
    )
    await worker.run_worker(settings, poll_interval_s=0.001)
    assert poll_count == 1
    assert closed == {"qdrant": True, "engine": True}
