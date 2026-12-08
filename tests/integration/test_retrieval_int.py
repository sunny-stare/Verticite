"""Integration tests for M3 dense indexing, Qdrant filtering, /retrieve, and rebuild."""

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
from qdrant_client import AsyncQdrantClient
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer

from groundrag.api.app import create_app
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.config import Environment, Settings
from groundrag.db.session import create_engine, create_session_factory
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.retrieval.rerank import FakeReranker
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, IngestRequest
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService

if TYPE_CHECKING:
    from collections.abc import Iterator

FIXTURES_ROOT = Path("tests/fixtures/docs")


@contextmanager
def _infra_urls() -> Iterator[tuple[str, str]]:
    pg_override = os.environ.get("TEST_DATABASE_URL")
    qdrant_override = os.environ.get("TEST_QDRANT_URL")
    if pg_override and qdrant_override:
        yield pg_override, qdrant_override
        return
    with (
        PostgresContainer("postgres:16", driver="asyncpg") as pg,
        DockerContainer("qdrant/qdrant:latest").with_exposed_ports(6333) as qdrant,
    ):
        qdrant_url = f"http://{qdrant.get_container_host_ip()}:{qdrant.get_exposed_port(6333)}"
        yield pg.get_connection_url(), qdrant_url


@pytest.mark.integration
async def test_dense_retrieval_filters_and_rebuild_against_real_qdrant() -> None:
    with _infra_urls() as (async_url, qdrant_url):
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        engine = create_engine(async_url)
        session_factory = create_session_factory(engine)
        qdrant_client = AsyncQdrantClient(url=qdrant_url, timeout=10)
        embedder = FakeEmbedder(dim=64)
        store = QdrantVectorStore(qdrant_client)

        try:
            chunk_cfg = ChunkingConfigDTO(
                strategy=ChunkingStrategy.HEADING_AWARE,
                chunk_size_tokens=50,
                overlap_tokens=10,
            )
            async with session_factory() as session:
                await IngestionService(
                    SqlAlchemyIngestionRepository(session),
                    corpora_root=FIXTURES_ROOT,
                ).ingest_corpus(IngestRequest(corpus="pg_sample", chunking=chunk_cfg))
                col = await IndexingService(
                    SqlAlchemyIndexRepository(session),
                    embedder,
                    store,
                ).index_corpus("pg_sample", chunk_cfg, rebuild=True)
                await session.commit()

            assert col.chunk_count > 0
            pts_first, _ = await qdrant_client.scroll(collection_name=col.name, limit=200)
            ids_first = sorted(str(p.id) for p in pts_first)

            # Rebuild from scratch directly from Postgres
            async with session_factory() as session:
                col_rebuilt = await IndexingService(
                    SqlAlchemyIndexRepository(session),
                    embedder,
                    store,
                ).index_corpus("pg_sample", chunk_cfg, rebuild=True)
                await session.commit()
            pts_rebuilt, _ = await qdrant_client.scroll(collection_name=col_rebuilt.name, limit=200)
            ids_rebuilt = sorted(str(p.id) for p in pts_rebuilt)
            assert ids_first == ids_rebuilt

            settings = Settings(
                _env_file=None,
                environment=Environment.TEST,
                database_url=async_url,
                qdrant_url=qdrant_url,
                embedding_model="fake",
                corpora_dir=str(FIXTURES_ROOT),
            )
            app = create_app(settings)
            async with app.router.lifespan_context(app):
                app.state.embedder = embedder
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    resp = await client.post(
                        "/api/v1/retrieve",
                        json={
                            "query": "B-tree indexes handle equality and range queries",
                            "top_k": 3,
                            "mode": "dense",
                            "filters": {"doc_type": ["markdown"], "version_label": ["16"]},
                        },
                    )
                    assert resp.status_code == 200
                    data = resp.json()
                    assert len(data["results"]) >= 1
                    assert all(
                        r["source_uri"] == "corpus://pg_sample/indexes.md" for r in data["results"]
                    )
                    assert data["embed_latency_ms"] >= 0
                    assert data["search_latency_ms"] >= 0

                    sec_resp = await client.post(
                        "/api/v1/retrieve",
                        json={
                            "query": "isolation level",
                            "top_k": 5,
                            "filters": {"section_path": "Chapter 13. Concurrency Control"},
                        },
                    )
                    assert sec_resp.status_code == 200
                    assert sec_resp.json()["results"]
                    assert all(
                        r["source_uri"] == "corpus://pg_sample/mvcc.html"
                        for r in sec_resp.json()["results"]
                    )

                    bad_resp = await client.post(
                        "/api/v1/retrieve",
                        json={"query": "test", "filters": {"not_allowed": ["abc"]}},
                    )
                    assert bad_resp.status_code == 422
                    assert bad_resp.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
        finally:
            await qdrant_client.close()
            await engine.dispose()


@pytest.mark.integration
async def test_hybrid_and_rerank_against_real_qdrant() -> None:
    with _infra_urls() as (async_url, qdrant_url):
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        engine = create_engine(async_url)
        session_factory = create_session_factory(engine)
        qdrant_client = AsyncQdrantClient(url=qdrant_url, timeout=10)
        dense_emb = FakeEmbedder(dim=64)
        sparse_emb = FakeSparseEmbedder()
        store = QdrantVectorStore(qdrant_client)

        try:
            chunk_cfg = ChunkingConfigDTO(
                strategy=ChunkingStrategy.HEADING_AWARE,
                chunk_size_tokens=60,
                overlap_tokens=10,
            )
            async with session_factory() as session:
                await IngestionService(
                    SqlAlchemyIngestionRepository(session),
                    corpora_root=FIXTURES_ROOT,
                ).ingest_corpus(IngestRequest(corpus="pg_sample", chunking=chunk_cfg))
                col = await IndexingService(
                    SqlAlchemyIndexRepository(session),
                    dense_emb,
                    store,
                    sparse_embedder=sparse_emb,
                ).index_corpus("pg_sample", chunk_cfg, rebuild=True)
                await session.commit()

            assert col.sparse_model == sparse_emb.name
            settings = Settings(
                _env_file=None,
                environment=Environment.TEST,
                database_url=async_url,
                qdrant_url=qdrant_url,
                embedding_model="fake",
                sparse_embedding_model="fake",
                reranker_enabled=True,
                reranker_model="fake",
                corpora_dir=str(FIXTURES_ROOT),
            )
            app = create_app(settings)
            async with app.router.lifespan_context(app):
                app.state.embedder = dense_emb
                app.state.sparse_embedder = sparse_emb
                app.state.reranker = FakeReranker()
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    hyb = await client.post(
                        "/api/v1/retrieve",
                        json={
                            "query": "B-tree indexes equality range queries",
                            "top_k": 3,
                            "k_prefetch": 15,
                            "mode": "hybrid",
                            "rerank": True,
                            "collection_name": col.name,
                        },
                    )
                    assert hyb.status_code == 200
                    data = hyb.json()
                    assert len(data["results"]) == 3
                    assert data["results"][0]["stage"] == "reranked"

                    hyb_no_rerank = await client.post(
                        "/api/v1/retrieve",
                        json={
                            "query": "MVCC isolation level",
                            "top_k": 3,
                            "mode": "hybrid",
                            "rerank": False,
                            "collection_name": col.name,
                        },
                    )
                    assert hyb_no_rerank.status_code == 200
                    assert hyb_no_rerank.json()["results"][0]["stage"] == "fused"

                    dense_on_hyb = await client.post(
                        "/api/v1/retrieve",
                        json={
                            "query": "MVCC isolation level",
                            "top_k": 2,
                            "mode": "dense",
                            "collection_name": col.name,
                        },
                    )
                    assert dense_on_hyb.status_code == 200
                    assert dense_on_hyb.json()["results"][0]["stage"] == "dense"
        finally:
            await qdrant_client.close()
            await engine.dispose()
