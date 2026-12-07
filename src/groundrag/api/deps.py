"""FastAPI dependency providers and infrastructure readiness probes."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Protocol, cast

import httpx
from fastapi import Depends, Request

from groundrag.db.session import check_database_health
from groundrag.errors import DependencyUnavailableError
from groundrag.logging import get_logger
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.services.ingestion_service import IngestionService

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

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


def get_session_factory(request: Request) -> "async_sessionmaker[AsyncSession]":
    """Return async SQLAlchemy session factory from app state."""
    return cast("async_sessionmaker[AsyncSession]", request.app.state.session_factory)


async def get_db_session(
    session_factory: Annotated["async_sessionmaker[AsyncSession]", Depends(get_session_factory)],
) -> AsyncIterator["AsyncSession"]:
    """Yield a transactional AsyncSession per request."""
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_ingestion_service(
    settings: Annotated["Settings", Depends(get_settings)],
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> IngestionService:
    """Construct an IngestionService backed by PostgreSQL."""
    return IngestionService(
        SqlAlchemyIngestionRepository(session),
        corpora_root=Path(settings.corpora_dir),
    )


class IngestionTaskContext:
    """Groups request-scoped ingestion service, session, and background runner deps."""

    def __init__(
        self,
        *,
        service: IngestionService,
        session: "AsyncSession",
        session_factory: "async_sessionmaker[AsyncSession]",
        corpora_root: Path,
    ) -> None:
        self.service = service
        self.session = session
        self.session_factory = session_factory
        self.corpora_root = corpora_root


def get_ingestion_task_context(
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    session: Annotated["AsyncSession", Depends(get_db_session)],
    session_factory: Annotated["async_sessionmaker[AsyncSession]", Depends(get_session_factory)],
    settings: Annotated["Settings", Depends(get_settings)],
) -> IngestionTaskContext:
    """Bundle dependencies needed to enqueue and schedule background ingestion."""
    return IngestionTaskContext(
        service=service,
        session=session,
        session_factory=session_factory,
        corpora_root=Path(settings.corpora_dir),
    )
