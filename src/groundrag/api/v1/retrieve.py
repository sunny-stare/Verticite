"""Vector retrieval endpoint (`POST /api/v1/retrieve`)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from groundrag.api.deps import get_retrieval_service
from groundrag.schemas.retrieval import RetrieveRequest, RetrieveResponse
from groundrag.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/retrieve", tags=["retrieval"])


@router.post("", response_model=RetrieveResponse)
async def retrieve_chunks(
    body: RetrieveRequest,
    service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> RetrieveResponse:
    """Retrieve top-k chunks with allow-listed metadata filters and latency breakdown."""
    return await service.retrieve(body)
