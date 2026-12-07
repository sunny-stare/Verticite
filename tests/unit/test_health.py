"""Unit tests for health endpoints, request IDs, and probe failures."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import respx
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from groundrag.api.app import create_app
from groundrag.api.deps import (
    PostgresReadinessProbe,
    QdrantReadinessProbe,
    get_postgres_probe,
    get_qdrant_probe,
    get_settings,
)
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.config import Environment, Settings
from groundrag.errors import DependencyUnavailableError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncEngine
    from starlette.types import Scope


class _HealthyProbe:
    async def check(self) -> None:
        return None


class _FailingProbe:
    def __init__(self, dependency: str) -> None:
        self._dependency = dependency

    async def check(self) -> None:
        raise DependencyUnavailableError(self._dependency)


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,
        environment=Environment.TEST,
        qdrant_url="http://qdrant.test:6333",
    )


def test_health_live_and_request_id_echo() -> None:
    app = create_app(_test_settings())
    with TestClient(app) as client:
        resp = client.get("/api/v1/health/live", headers={"X-Request-ID": "req-abc-123"})
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}
        assert resp.headers["X-Request-ID"] == "req-abc-123"


def test_invalid_request_id_is_replaced_with_uuid() -> None:
    app = create_app(_test_settings())
    with TestClient(app) as client:
        resp = client.get("/api/v1/health/live", headers={"X-Request-ID": "bad id with spaces!"})
        assert resp.status_code == 200
        returned_id = resp.headers["X-Request-ID"]
        assert returned_id != "bad id with spaces!"
        assert len(returned_id) == 36


def test_health_ready_returns_200_when_both_probes_healthy() -> None:
    app = create_app(_test_settings())
    app.dependency_overrides[get_postgres_probe] = _HealthyProbe
    app.dependency_overrides[get_qdrant_probe] = _HealthyProbe

    with TestClient(app) as client:
        resp = client.get("/api/v1/health/ready")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "checks": {"postgres": "ok", "qdrant": "ok"}}


def test_health_ready_returns_503_when_qdrant_unhealthy() -> None:
    app = create_app(_test_settings())
    app.dependency_overrides[get_postgres_probe] = _HealthyProbe
    app.dependency_overrides[get_qdrant_probe] = lambda: _FailingProbe("qdrant")

    with TestClient(app) as client:
        resp = client.get("/api/v1/health/ready", headers={"X-Request-ID": "req-down"})
        assert resp.status_code == 503
        assert resp.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
        assert resp.headers["X-Request-ID"] == "req-down"
        assert resp.json()["code"] == "dependency_unavailable"
        assert "qdrant" in resp.json()["detail"]


def test_health_ready_returns_503_when_postgres_unhealthy() -> None:
    app = create_app(_test_settings())
    app.dependency_overrides[get_postgres_probe] = lambda: _FailingProbe("postgres")
    app.dependency_overrides[get_qdrant_probe] = _HealthyProbe

    with TestClient(app) as client:
        resp = client.get("/api/v1/health/ready")
        assert resp.status_code == 503
        assert resp.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
        assert "postgres" in resp.json()["detail"]


@respx.mock
async def test_qdrant_probe_checks_readyz_endpoint() -> None:
    route_ok = respx.get("http://qdrant.test:6333/readyz").mock(
        return_value=httpx.Response(200, text="all shards are ready"),
    )
    async with httpx.AsyncClient(base_url="http://qdrant.test:6333") as client:
        probe = QdrantReadinessProbe(client, timeout_s=1.0)
        await probe.check()
    assert route_ok.called

    respx.get("http://qdrant.test:6333/readyz").mock(
        return_value=httpx.Response(503, text="not ready"),
    )
    async with httpx.AsyncClient(base_url="http://qdrant.test:6333") as client:
        probe = QdrantReadinessProbe(client, timeout_s=1.0)
        with pytest.raises(DependencyUnavailableError) as exc_info:
            await probe.check()
        assert exc_info.value.dependency == "qdrant"

    respx.get("http://qdrant.test:6333/readyz").mock(
        side_effect=httpx.ConnectError("connection refused"),
    )
    async with httpx.AsyncClient(base_url="http://qdrant.test:6333") as client:
        probe = QdrantReadinessProbe(client, timeout_s=1.0)
        with pytest.raises(DependencyUnavailableError) as exc_info:
            await probe.check()
        assert exc_info.value.dependency == "qdrant"


async def test_postgres_probe_and_state_getters() -> None:
    class _Conn:
        async def execute(self, _stmt: object) -> None:
            raise OperationalError("SELECT 1", {}, Exception("down"))

    class _Eng:
        @asynccontextmanager
        async def connect(self) -> AsyncIterator[_Conn]:
            yield _Conn()

    probe = PostgresReadinessProbe(cast("AsyncEngine", _Eng()), timeout_s=1.0)
    with pytest.raises(DependencyUnavailableError) as exc_info:
        await probe.check()
    assert exc_info.value.dependency == "postgres"

    settings = _test_settings()
    app = create_app(settings)
    with TestClient(app) as client:
        scope = cast("Scope", {"type": "http", "app": client.app})
        req = Request(scope)
        assert get_settings(req) == settings
        assert isinstance(get_postgres_probe(req), PostgresReadinessProbe)
        assert isinstance(get_qdrant_probe(req), QdrantReadinessProbe)
