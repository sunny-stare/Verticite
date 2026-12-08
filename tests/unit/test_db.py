"""Unit tests for DB base metadata and health check helper."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, cast

import pytest
from sqlalchemy.exc import OperationalError

from groundrag.db.base import NAMING_CONVENTION, Base
from groundrag.db.session import check_database_health, session_scope
from groundrag.errors import DependencyUnavailableError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker


class _FakeConnection:
    def __init__(self, *, should_fail: bool = False) -> None:
        self._should_fail = should_fail
        self.executed = False

    async def execute(self, _stmt: object) -> None:
        if self._should_fail:
            raise OperationalError("SELECT 1", {}, Exception("connection lost"))
        self.executed = True


class _FakeEngine:
    def __init__(self, conn: _FakeConnection) -> None:
        self._conn = conn

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[_FakeConnection]:
        yield self._conn


class _FakeSession:
    def __init__(self) -> None:
        self.entered = False
        self.exited = False

    async def __aenter__(self) -> _FakeSession:
        self.entered = True
        return self

    async def __aexit__(self, *_args: object) -> None:
        self.exited = True


def test_base_uses_naming_convention() -> None:
    assert Base.metadata.naming_convention == NAMING_CONVENTION


async def test_check_database_health_succeeds_and_maps_errors() -> None:
    conn = _FakeConnection()
    await check_database_health(cast("AsyncEngine", _FakeEngine(conn)), timeout_s=1.0)
    assert conn.executed is True

    failing = _FakeConnection(should_fail=True)
    with pytest.raises(DependencyUnavailableError) as exc_info:
        await check_database_health(cast("AsyncEngine", _FakeEngine(failing)), timeout_s=1.0)
    assert exc_info.value.dependency == "postgres"


async def test_session_scope_yields_and_closes() -> None:
    fake_session = _FakeSession()

    def _factory() -> _FakeSession:
        return fake_session

    items = [
        s
        async for s in session_scope(
            cast("async_sessionmaker[AsyncSession]", _factory),
        )
    ]
    assert len(items) == 1
    assert fake_session.entered is True
    assert fake_session.exited is True
