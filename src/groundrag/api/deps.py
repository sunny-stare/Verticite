"""FastAPI dependency providers and infrastructure readiness probes."""

from typing import TYPE_CHECKING, Protocol, cast

import httpx
from fastapi import Request

from groundrag.db.session import check_database_health
from groundrag.errors import DependencyUnavailableError
from groundrag.logging import get_logger

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from groundrag.config import Settings

_log = get_logger(__name__)


class ReadinessProbe(Protocol):
    """Health readiness probe contract for a single backing service."""

    async def check(self) -> None:
        """Raise DependencyUnavailableError if the dependency is not ready."""
        ...


class PostgresReadinessProbe:
    """Checks PostgreSQL readiness via bounded SELECT 1."""

    def __init__(self, engine: "AsyncEngine", *, timeout_s: float = 2.0) -> None:
        self._engine = engine
        self._timeout_s = timeout_s

    async def check(self) -> None:
        """Verify PostgreSQL accepts queries."""
        await check_database_health(self._engine, timeout_s=self._timeout_s)


class QdrantReadinessProbe:
    """Checks Qdrant readiness via its /readyz HTTP endpoint."""

    def __init__(self, client: httpx.AsyncClient, *, timeout_s: float = 2.0) -> None:
        self._client = client
        self._timeout_s = timeout_s

    async def check(self) -> None:
        """Verify Qdrant responds 200 on /readyz."""
        try:
            response = await self._client.get("/readyz", timeout=self._timeout_s)
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            _log.warning("qdrant_health_check_failed", error_type=type(exc).__name__)
            raise DependencyUnavailableError("qdrant") from exc
        if response.status_code != httpx.codes.OK:
            _log.warning("qdrant_health_check_unhealthy", status_code=response.status_code)
            raise DependencyUnavailableError("qdrant")


def get_settings(request: Request) -> "Settings":
    """Return application settings from app state."""
    return cast("Settings", request.app.state.settings)


def get_postgres_probe(request: Request) -> ReadinessProbe:
    """Return the PostgreSQL readiness probe from app state."""
    return cast("ReadinessProbe", request.app.state.postgres_probe)


def get_qdrant_probe(request: Request) -> ReadinessProbe:
    """Return the Qdrant readiness probe from app state."""
    return cast("ReadinessProbe", request.app.state.qdrant_probe)
