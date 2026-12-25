"""Query endpoint (`POST /api/v1/query`) for grounded agent answers."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from groundrag.api.auth import ApiKeyPrincipal, require_scope
from groundrag.api.demo_guard import (
    RateLimiter,
    client_ip_from_request,
    get_rate_limiter,
    match_canned_example,
)
from groundrag.api.deps import get_query_service, get_settings
from groundrag.config import Settings
from groundrag.errors import DomainValidationError, RateLimitError
from groundrag.schemas.agent import AnswerPayload, QueryRequest
from groundrag.services.query_service import QueryService

router = APIRouter(tags=["query"])


@router.post("/query", response_model=AnswerPayload)
async def query_agent(
    *,
    request: Request,
    body: QueryRequest,
    service: Annotated[QueryService, Depends(get_query_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    principal: Annotated[ApiKeyPrincipal | None, Depends(require_scope("query"))],
) -> AnswerPayload:
    """Run the LangGraph agent and return a cited answer or abstention."""
    rate_key = (
        f"key:{principal.name}"
        if principal is not None
        else client_ip_from_request(request, trusted_proxy_cidrs=settings.trusted_proxy_cidrs)
    )
    await rate_limiter.check(rate_key)
    if len(body.query) > settings.query_max_length:
        raise DomainValidationError(
            f"Query length ({len(body.query)}) exceeds limit ({settings.query_max_length}).",
            code="query_too_long",
        )
    if body.options.top_k > settings.query_max_top_k:
        raise DomainValidationError(
            f"top_k ({body.options.top_k}) exceeds limit ({settings.query_max_top_k}).",
            code="top_k_too_large",
        )
    daily_spend = await service.get_daily_spend_usd()
    if daily_spend >= settings.query_daily_budget_usd:
        canned = match_canned_example(body.query)
        if canned is not None:
            return canned
        raise RateLimitError(
            "Daily query budget exhausted.",
            code="daily_budget_exceeded",
        )
    return await service.query(body)
