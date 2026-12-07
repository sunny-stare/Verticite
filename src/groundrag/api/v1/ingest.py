"""Ingestion API endpoints (`POST /ingest`, `GET /ingest/{job_id}`)."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, status

from groundrag.api.deps import (
    IngestionTaskContext,
    get_ingestion_service,
    get_ingestion_task_context,
)
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.schemas.ingestion import (
    CorpusManifest,
    IngestAcceptedResponse,
    IngestionJobResponse,
    IngestRequest,
)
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
) -> None:
    async with session_factory() as bg_session:
        try:
            svc = IngestionService(
                SqlAlchemyIngestionRepository(bg_session),
                corpora_root=corpora_root,
            )
            await svc.run_job(job_id, corpus_id, manifest, request)
            await bg_session.commit()
        except Exception:
            await bg_session.rollback()
            raise


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=IngestAcceptedResponse)
async def start_ingestion(
    body: IngestRequest,
    background_tasks: BackgroundTasks,
    ctx: Annotated[IngestionTaskContext, Depends(get_ingestion_task_context)],
) -> IngestAcceptedResponse:
    """Validate corpus manifest, enqueue an ingestion job, and run it in the background."""
    job_id, corpus_id, manifest = await ctx.service.enqueue_ingestion(body)
    await ctx.session.commit()
    background_tasks.add_task(
        _run_background_ingestion,
        session_factory=ctx.session_factory,
        corpora_root=ctx.corpora_root,
        job_id=job_id,
        corpus_id=corpus_id,
        manifest=manifest,
        request=body,
    )
    return IngestAcceptedResponse(job_id=job_id)


@router.get("/{job_id}", response_model=IngestionJobResponse)
async def get_ingestion_job(
    job_id: UUID,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> IngestionJobResponse:
    """Return status, counts, and per-document errors for an ingestion job."""
    return await service.get_job(job_id)
