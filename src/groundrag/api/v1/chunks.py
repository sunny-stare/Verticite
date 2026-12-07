"""Chunk provenance endpoint."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends

from groundrag.api.deps import get_ingestion_service
from groundrag.schemas.ingestion import ChunkResponse
from groundrag.services.ingestion_service import IngestionService

router = APIRouter(prefix="/chunks", tags=["chunks"])


@router.get("/{chunk_id}", response_model=ChunkResponse)
async def get_chunk(
    chunk_id: UUID,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> ChunkResponse:
    """Return chunk text and provenance (`source_uri`, `section_path`, page range)."""
    return await service.get_chunk(chunk_id)
