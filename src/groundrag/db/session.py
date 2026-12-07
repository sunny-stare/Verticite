"""Async SQLAlchemy engine, session factory, and health check."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from groundrag.errors import DependencyUnavailableError
from groundrag.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_log = get_logger(__name__)


def create_engine(database_url: str, *, echo: bool = False) -> AsyncEngine:
    """Create an async SQLAlchemy engine with connection pre-ping."""
    return create_async_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to an engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


async def session_scope(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Yield an async database session and close it on exit."""
    async with session_factory() as session:
        yield session


async def check_database_health(engine: AsyncEngine, *, timeout_s: float = 2.0) -> None:
    """Verify PostgreSQL connectivity with a bounded SELECT 1 query."""
    try:
        async with asyncio.timeout(timeout_s), engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except (TimeoutError, SQLAlchemyError, OSError) as exc:
        _log.warning("database_health_check_failed", error_type=type(exc).__name__)
        raise DependencyUnavailableError("postgres") from exc
