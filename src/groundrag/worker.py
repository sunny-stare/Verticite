"""Standalone ingestion & indexing worker consuming `ingestion_jobs` via SKIP LOCKED."""

from __future__ import annotations

import asyncio
import contextlib
import signal
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from qdrant_client import AsyncQdrantClient
from sqlalchemy import select

from groundrag.config import Settings
from groundrag.db.models.ingestion import IngestionJob
from groundrag.db.session import create_engine, create_session_factory
from groundrag.embeddings.base import Embedder, FakeEmbedder, FakeSparseEmbedder, SparseEmbedder
from groundrag.embeddings.sparse import FastEmbedSparseEmbedder
from groundrag.embeddings.st_embedder import SentenceTransformerEmbedder
from groundrag.ingestion.discover import load_corpus_manifest
from groundrag.logging import configure_logging, get_logger
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.schemas.ingestion import IngestionCounts, IngestRequest, JobStatus
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from groundrag.retrieval.base import VectorStore

_log = get_logger(__name__)


async def claim_next_queued_job(session: AsyncSession) -> tuple[UUID, UUID, IngestRequest] | None:
    """Atomically claim the oldest queued ingestion job using `FOR UPDATE SKIP LOCKED`."""
    stmt = (
        select(IngestionJob)
        .where(IngestionJob.status == JobStatus.QUEUED)
        .order_by(IngestionJob.created_at.asc())
        .with_for_update(skip_locked=True)
        .limit(1)
    )
    row = (await session.execute(stmt)).scalar_one_or_none()
    if row is None:
        return None
    row.status = JobStatus.RUNNING
    req = IngestRequest.model_validate(row.params)
    await session.flush()
    return row.id, row.corpus_id, req


async def process_one_job(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    corpora_root: Path,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder | None,
    vector_store: VectorStore,
) -> bool:
    """Claim and process a single queued ingestion job. Return True if work was executed."""
    async with session_factory() as claim_session:
        claimed = await claim_next_queued_job(claim_session)
        await claim_session.commit()
    if claimed is None:
        return False

    job_id, corpus_id, request = claimed
    _log.info("worker_claimed_job", job_id=str(job_id), corpus=request.corpus)
    async with session_factory() as work_session:
        try:
            manifest, _ = load_corpus_manifest(corpora_root / request.corpus)
            ing_svc = IngestionService(
                SqlAlchemyIngestionRepository(work_session),
                corpora_root=corpora_root,
            )
            job = await ing_svc.run_job(job_id, corpus_id, manifest, request)
            if job.status == JobStatus.COMPLETED:
                indexer = IndexingService(
                    SqlAlchemyIndexRepository(work_session),
                    embedder,
                    vector_store,
                    sparse_embedder=sparse_embedder,
                )
                await indexer.index_corpus(
                    request.corpus,
                    request.chunking,
                    rebuild=request.rebuild,
                )
            await work_session.commit()
            _log.info("worker_finished_job", job_id=str(job_id), status=job.status.value)
        except Exception as exc:
            await work_session.rollback()
            _log.exception("worker_job_failed", job_id=str(job_id))
            with contextlib.suppress(Exception):
                await SqlAlchemyIngestionRepository(work_session).complete_job(
                    job_id,
                    status=JobStatus.FAILED,
                    counts=IngestionCounts(),
                    finished_at=datetime.now(tz=UTC),
                    error=f"{type(exc).__name__}: {exc}",
                )
                await work_session.commit()
            raise
    return True


async def run_worker(settings: Settings | None = None, *, poll_interval_s: float = 2.0) -> None:
    """Run the background ingestion worker loop until terminated."""
    resolved = settings or Settings()
    configure_logging(log_level=resolved.log_level, environment=resolved.environment)
    engine = create_engine(resolved.database_url)
    session_factory = create_session_factory(engine)
    qdrant_client = AsyncQdrantClient(
        url=resolved.qdrant_url,
        timeout=int(max(1.0, resolved.health_check_timeout_s)),
        check_compatibility=False,
    )
    embedder: Embedder = (
        FakeEmbedder()
        if resolved.embedding_model == "fake"
        else SentenceTransformerEmbedder(resolved.embedding_model)
    )
    sparse_embedder: SparseEmbedder | None
    if not resolved.sparse_embedding_model:
        sparse_embedder = None
    elif resolved.embedding_model == "fake" or resolved.sparse_embedding_model == "fake":
        sparse_embedder = FakeSparseEmbedder()
    else:
        sparse_embedder = FastEmbedSparseEmbedder(resolved.sparse_embedding_model)
    vector_store = QdrantVectorStore(qdrant_client)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # Windows event loop fallback
            loop.add_signal_handler(sig, stop_event.set)

    _log.info("worker_started", corpora_dir=resolved.corpora_dir)
    try:
        while not stop_event.is_set():
            try:
                did_work = await process_one_job(
                    session_factory=session_factory,
                    corpora_root=Path(resolved.corpora_dir),
                    embedder=embedder,
                    sparse_embedder=sparse_embedder,
                    vector_store=vector_store,
                )
            except Exception:
                did_work = False
            if not did_work:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_s)
                except TimeoutError:
                    continue
    finally:
        await qdrant_client.close()
        await engine.dispose()
        _log.info("worker_stopped")


def main() -> None:
    """CLI entrypoint for `python -m groundrag.worker`."""
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
