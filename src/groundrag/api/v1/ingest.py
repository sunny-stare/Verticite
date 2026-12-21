"""Ingestion API endpoints (`POST /ingest`, `GET /ingest/{job_id}`)."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, status

from groundrag.api.auth import require_scope
from groundrag.api.demo_guard import require_writable
from groundrag.api.deps import (
    IngestionTaskContext,
    get_ingestion_service,
    get_ingestion_task_context,
    get_settings,
)
from groundrag.config import Settings
from groundrag.embeddings.base import Embedder, SparseEmbedder
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.base import VectorStore
from groundrag.schemas.ingestion import (
    CorpusManifest,
    IngestAcceptedResponse,
    IngestionJobResponse,
    IngestRequest,
    JobStatus,
)
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

router = APIRouter(prefix="/ingest", tags=["ingestion"])


async def _run_background_ingestion(
    *,
    session_factory: "async_sessionmaker[AsyncSession]",
    corpora_root: Path,
    job_id: UUID,
    corpus_id: UUID,
    manifest: CorpusManifest,
    request: IngestRequest,
    embedder: Embedder | None = None,
    sparse_embedder: SparseEmbedder | None = None,
    vector_store: VectorStore | None = None,
) -> None:
    async with session_factory() as bg_session:
        try:
            svc = IngestionService(
                SqlAlchemyIngestionRepository(bg_session),
                corpora_root=corpora_root,
            )
            job = await svc.run_job(job_id, corpus_id, manifest, request)
            if (
                job.status == JobStatus.COMPLETED
                and embedder is not None
                and vector_store is not None
            ):
                indexer = IndexingService(
                    SqlAlchemyIndexRepository(bg_session),
                    embedder,
                    vector_store,
                    sparse_embedder=sparse_embedder,
                )
                await indexer.index_corpus(
                    request.corpus,
                    request.chunking,
                    rebuild=request.rebuild,
                )
            await bg_session.commit()
        except Exception:
            await bg_session.rollback()
            raise


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestAcceptedResponse,
    dependencies=[Depends(require_writable), Depends(require_scope("admin"))],
)
async def start_ingestion(
    body: IngestRequest,
    background_tasks: BackgroundTasks,
    ctx: Annotated[IngestionTaskContext, Depends(get_ingestion_task_context)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> IngestAcceptedResponse:
    """Validate corpus manifest and enqueue an ingestion job (worker or in-process)."""
    job_id, corpus_id, manifest = await ctx.service.enqueue_ingestion(body)
    await ctx.session.commit()
    if settings.ingest_execution_mode == "in_process":
        background_tasks.add_task(
            _run_background_ingestion,
            session_factory=ctx.session_factory,
            corpora_root=ctx.corpora_root,
            job_id=job_id,
            corpus_id=corpus_id,
            manifest=manifest,
            request=body,
            embedder=ctx.embedder,
            sparse_embedder=ctx.sparse_embedder,
            vector_store=ctx.vector_store,
        )
    return IngestAcceptedResponse(job_id=job_id)


@router.get("/{job_id}", response_model=IngestionJobResponse)
async def get_ingestion_job(
    job_id: UUID,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> IngestionJobResponse:
    """Return status, counts, and per-document errors for an ingestion job."""
    return await service.get_job(job_id)
