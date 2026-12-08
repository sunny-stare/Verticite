"""Integration tests for M2 ingestion pipeline against real PostgreSQL 16."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer

from groundrag.api.app import create_app
from groundrag.config import Environment, Settings
from groundrag.db.session import create_engine, create_session_factory
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, IngestRequest
from groundrag.services.ingestion_service import IngestionService

if TYPE_CHECKING:
    from collections.abc import Iterator

FIXTURES_ROOT = Path("tests/fixtures/docs")


@contextmanager
def _postgres_url() -> Iterator[str]:
    override = os.environ.get("TEST_DATABASE_URL")
    if override:
        yield override
        return
    with PostgresContainer("postgres:16", driver="asyncpg") as pg:
        yield pg.get_connection_url()


@pytest.mark.integration
async def test_ingestion_idempotency_errors_and_provenance_in_postgres() -> None:
    with _postgres_url() as async_url:
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        engine = create_engine(async_url)
        session_factory = create_session_factory(engine)
        try:
            req = IngestRequest(
                corpus="pg_sample",
                chunking=ChunkingConfigDTO(
                    strategy=ChunkingStrategy.HEADING_AWARE,
                    chunk_size_tokens=50,
                    overlap_tokens=10,
                ),
            )
            async with session_factory() as session:
                svc = IngestionService(
                    SqlAlchemyIngestionRepository(session),
                    corpora_root=FIXTURES_ROOT,
                )
                job1 = await svc.ingest_corpus(req)
                await session.commit()

            assert job1.counts.docs_ingested == 3
            assert job1.counts.failures == 1
            assert len(job1.errors) == 1
            assert job1.errors[0].source_uri == "corpus://pg_sample/corrupt.pdf"

            async with session_factory() as session:
                doc_count_1 = int(
                    (await session.execute(text("SELECT count(*) FROM documents"))).scalar_one()
                )
                chunk_count_1 = int(
                    (await session.execute(text("SELECT count(*) FROM chunks"))).scalar_one()
                )
                svc2 = IngestionService(
                    SqlAlchemyIngestionRepository(session),
                    corpora_root=FIXTURES_ROOT,
                )
                job2 = await svc2.ingest_corpus(req)
                await session.commit()
                doc_count_2 = int(
                    (await session.execute(text("SELECT count(*) FROM documents"))).scalar_one()
                )
                chunk_count_2 = int(
                    (await session.execute(text("SELECT count(*) FROM chunks"))).scalar_one()
                )

            assert job2.counts.docs_ingested == 0
            assert job2.counts.docs_skipped == 3
            assert doc_count_2 == doc_count_1 == 3
            assert chunk_count_2 == chunk_count_1 > 0

            settings = Settings(
                _env_file=None,
                environment=Environment.TEST,
                database_url=async_url,
                corpora_dir=str(FIXTURES_ROOT),
            )
            app = create_app(settings)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    docs_resp = await client.get("/api/v1/documents")
                    assert docs_resp.status_code == 200
                    assert len(docs_resp.json()["items"]) == 3

                    async with session_factory() as session:
                        first_chunk_id = (
                            await session.execute(text("SELECT id FROM chunks LIMIT 1"))
                        ).scalar_one()
                    chunk_resp = await client.get(f"/api/v1/chunks/{first_chunk_id}")
                    assert chunk_resp.status_code == 200
                    assert chunk_resp.json()["source_uri"].startswith("corpus://pg_sample/")
        finally:
            await engine.dispose()
