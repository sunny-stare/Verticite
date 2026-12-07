"""Liveness and readiness health endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from groundrag.api.deps import ReadinessProbe, get_postgres_probe, get_qdrant_probe
from groundrag.schemas.health import LiveResponse, ReadinessChecks, ReadyResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", response_model=LiveResponse)
async def health_live() -> LiveResponse:
    """Process liveness probe (no external dependencies)."""
    return LiveResponse(status="ok")


@router.get("/ready", response_model=ReadyResponse)
async def health_ready(
    postgres_probe: Annotated[ReadinessProbe, Depends(get_postgres_probe)],
    qdrant_probe: Annotated[ReadinessProbe, Depends(get_qdrant_probe)],
) -> ReadyResponse:
    """Readiness probe verifying both PostgreSQL and Qdrant."""
    await postgres_probe.check()
    await qdrant_probe.check()
    return ReadyResponse(status="ok", checks=ReadinessChecks())
