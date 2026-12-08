"""Run inspection endpoints (`GET /api/v1/runs/{run_id}`, `/trace`)."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends

from groundrag.api.deps import get_query_service
from groundrag.schemas.agent import AgentRunDetailResponse, AgentRunTraceResponse
from groundrag.services.query_service import QueryService

router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("/{run_id}", response_model=AgentRunDetailResponse)
async def get_agent_run(
    run_id: UUID,
    service: Annotated[QueryService, Depends(get_query_service)],
) -> AgentRunDetailResponse:
    """Return stored agent run metadata and final AnswerPayload."""
    return await service.get_run(run_id)


@router.get("/{run_id}/trace", response_model=AgentRunTraceResponse)
async def get_agent_run_trace(
    run_id: UUID,
    service: Annotated[QueryService, Depends(get_query_service)],
) -> AgentRunTraceResponse:
    """Return full agent run trace including steps, passages, and citations."""
    return await service.get_run_trace(run_id)
