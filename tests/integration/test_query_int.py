"""Integration tests for M6 `/query`, `/runs/{id}`, and DB trace persistence."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer

from groundrag.db.session import create_engine, create_session_factory
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.llm.fake import FakeLLM
from groundrag.repositories.agent_repo import SqlAlchemyAgentRepository
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.schemas.agent import (
    AgentRunStatus,
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    GradeEvidenceOutput,
    QueryClass,
    QueryOptions,
    QueryRequest,
)
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, IngestRequest
from groundrag.schemas.retrieval import RetrievalConfig, RetrievalMode
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.query_service import QueryService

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
async def test_query_persists_full_trace_in_postgres_and_qdrant() -> None:
    with _infra_urls() as (async_url, qdrant_url):
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        engine = create_engine(async_url)
        session_factory = create_session_factory(engine)
        qdrant_client = AsyncQdrantClient(url=qdrant_url, timeout=10)
        embedder = FakeEmbedder(dim=64)
        sparse_embedder = FakeSparseEmbedder()
        store = QdrantVectorStore(qdrant_client)

        try:
            chunk_cfg = ChunkingConfigDTO(
                strategy=ChunkingStrategy.HEADING_AWARE,
                chunk_size_tokens=80,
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
                    sparse_embedder=sparse_embedder,
                ).index_corpus("pg_sample", chunk_cfg, rebuild=True)
                await session.commit()

            dense = DenseRetriever(embedder, store)
            hybrid = HybridRetriever(embedder, sparse_embedder, store)
            pre_chunks = await hybrid.retrieve(
                "How do B-tree indexes work?",
                RetrievalConfig(
                    collection_name=col.name,
                    top_k=3,
                    mode=RetrievalMode.HYBRID,
                    dense_vector_name="dense",
                ),
            )
            assert pre_chunks
            target_chunk = pre_chunks[0]
            quote_words = " ".join(target_chunk.text.split()[:6])

            llm = FakeLLM(
                [
                    ClassifyOutput(query_class=QueryClass.FACTUAL),
                    GradeEvidenceOutput(sufficient=True),
                    GenerateOutput(
                        answer=f"According to the docs, {quote_words} [1].",
                        citations=(
                            DraftCitation(
                                marker=1,
                                chunk_id=target_chunk.chunk_id,
                                quote=quote_words,
                            ),
                        ),
                    ),
                ]
            )

            async with session_factory() as session:
                svc = QueryService(
                    agent_repo=SqlAlchemyAgentRepository(session),
                    index_repo=SqlAlchemyIndexRepository(session),
                    llm=llm,
                    dense_retriever=dense,
                    hybrid_retriever=hybrid,
                    default_dense_model=embedder.name,
                    llm_model="fake-llm",
                )
                payload = await svc.query(
                    QueryRequest(
                        query="How do B-tree indexes work?",
                        options=QueryOptions(
                            top_k=3,
                            mode=RetrievalMode.HYBRID,
                            collection_name=col.name,
                        ),
                    )
                )
                await session.commit()

            assert payload.status == AgentRunStatus.ANSWERED
            assert len(payload.citations) == 1

            async with session_factory() as session:
                svc_read = QueryService(
                    agent_repo=SqlAlchemyAgentRepository(session),
                    index_repo=SqlAlchemyIndexRepository(session),
                    llm=llm,
                    dense_retriever=dense,
                    hybrid_retriever=hybrid,
                    default_dense_model=embedder.name,
                )
                trace = await svc_read.get_run_trace(payload.run_id)

            assert trace.run.id == payload.run_id
            assert trace.run.status == AgentRunStatus.ANSWERED
            assert [s.node for s in trace.steps] == [
                "classify",
                "retrieve",
                "grade_evidence",
                "generate",
                "validate_citations",
                "finalize",
            ]
            assert len(trace.retrieved_passages) >= 1
            assert len(trace.citations) == 1
            assert trace.citations[0].validated is True
        finally:
            await qdrant_client.close()
            await engine.dispose()
