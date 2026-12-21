"""Approval endpoint (`POST /api/v1/approvals/{tool_call_id}`) for consequential tools."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends

from groundrag.api.auth import require_scope
from groundrag.api.demo_guard import require_writable
from groundrag.api.deps import get_approval_service
from groundrag.schemas.agent import ApprovalDecisionRequest, ApprovalDecisionResponse
from groundrag.services.approval_service import ApprovalService

router = APIRouter(prefix="/approvals", tags=["approvals"])


@router.post(
    "/{tool_call_id}",
    response_model=ApprovalDecisionResponse,
    dependencies=[Depends(require_writable), Depends(require_scope("admin"))],
)
async def decide_tool_approval(
    tool_call_id: UUID,
    body: ApprovalDecisionRequest,
    service: Annotated[ApprovalService, Depends(get_approval_service)],
) -> ApprovalDecisionResponse:
    """Approve or reject a pending consequential tool call and resume the run."""
    return await service.decide(tool_call_id, body)
