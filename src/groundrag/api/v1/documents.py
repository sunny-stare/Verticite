"""Document provenance browsing endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from groundrag.api.deps import get_ingestion_service
from groundrag.schemas.ingestion import DocumentDetail, DocumentListResponse
from groundrag.services.ingestion_service import IngestionService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    corpus: str | None = None,
) -> DocumentListResponse:
    """List ingested documents with cursor pagination."""
    return await service.list_documents(cursor=cursor, limit=limit, corpus_name=corpus)


@router.get("/{document_id}", response_model=DocumentDetail)
async def get_document(
    document_id: UUID,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> DocumentDetail:
    """Return metadata and chunk count for a single document."""
    return await service.get_document(document_id)
