"""Integration tests for Postgres, Qdrant, Alembic, and /health/ready."""

from __future__ import annotations

import asyncio

import anyio
import httpx
import pytest
from alembic import command
from alembic.config import Config
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer

from groundrag.api.app import create_app
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.config import Environment, Settings


async def _wait_for_qdrant(qdrant_url: str, *, timeout_s: float = 30.0) -> None:
    async with httpx.AsyncClient(base_url=qdrant_url, timeout=1.0) as client:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            try:
                resp = await client.get("/readyz")
                if resp.status_code == httpx.codes.OK:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    msg = f"Qdrant did not become ready within {timeout_s}s"
    raise TimeoutError(msg)


@pytest.mark.integration
async def test_health_ready_and_alembic_with_real_postgres_and_qdrant() -> None:
    with (
        PostgresContainer("postgres:16", driver="asyncpg") as pg,
        DockerContainer("qdrant/qdrant:latest").with_exposed_ports(6333) as qdrant,
    ):
        async_url = pg.get_connection_url()
        qdrant_port = qdrant.get_exposed_port(6333)
        qdrant_url = f"http://{qdrant.get_container_host_ip()}:{qdrant_port}"
        await _wait_for_qdrant(qdrant_url)

        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        settings = Settings(
            _env_file=None,
            environment=Environment.TEST,
            database_url=async_url,
            qdrant_url=qdrant_url,
        )
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                live_resp = await client.get("/api/v1/health/live")
                assert live_resp.status_code == 200

                ready_resp = await client.get("/api/v1/health/ready")
                assert ready_resp.status_code == 200
                assert ready_resp.json()["status"] == "ok"

                await anyio.to_thread.run_sync(qdrant.get_wrapped_container().stop)
                down_resp = await client.get("/api/v1/health/ready")
                assert down_resp.status_code == 503
                assert down_resp.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
