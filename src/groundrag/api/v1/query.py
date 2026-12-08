"""Query endpoint (`POST /api/v1/query`) for grounded agent answers."""

from typing import Annotated

from fastapi import APIRouter, Depends

from groundrag.api.deps import get_query_service
from groundrag.schemas.agent import AnswerPayload, QueryRequest
from groundrag.services.query_service import QueryService

router = APIRouter(tags=["query"])


@router.post("/query", response_model=AnswerPayload)
async def query_agent(
    body: QueryRequest,
    service: Annotated[QueryService, Depends(get_query_service)],
) -> AnswerPayload:
    """Run the LangGraph agent and return a cited answer or abstention."""
    return await service.query(body)
