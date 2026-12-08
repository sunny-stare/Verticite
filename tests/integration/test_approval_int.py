"""Integration test for M7 consequential tool approval & restart safety on Postgres + Qdrant."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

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
    ApprovalDecisionRequest,
    ApprovalStatus,
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    QueryClass,
    QueryOptions,
    QueryRequest,
    ToolSelectionOutput,
)
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, IngestRequest
from groundrag.schemas.retrieval import RetrievalMode
from groundrag.services.approval_service import ApprovalService
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.query_service import QueryService
from groundrag.tools.calculator import CalculatorTool
from groundrag.tools.consequential import CreateTicketTool
from groundrag.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic import BaseModel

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


def _ticket_responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
    if schema is ClassifyOutput:
        return ClassifyOutput(query_class=QueryClass.LOOKUP)
    if schema is ToolSelectionOutput:
        return ToolSelectionOutput(
            tool_name="create_ticket",
            args={"title": "PG16 doc fix", "description": "Clarify B-tree", "priority": "medium"},
            reason="User asked to create a ticket.",
        )
    if schema is GenerateOutput:
        m = re.search(r'tool_call_id="([^"]+)"[^>]*>\n(.*?)\n</tool_result>', user, re.DOTALL)
        assert m is not None
        tc_id = m.group(1)
        summary = m.group(2).strip()
        return GenerateOutput(
            answer=f"Created ticket: {summary} [1].",
            citations=(DraftCitation(marker=1, tool_call_id=UUID(tc_id), quote=summary),),
        )
    raise AssertionError(schema)


@pytest.mark.integration
async def test_consequential_tool_persists_and_resumes_across_engine_restart() -> None:
    with _infra_urls() as (async_url, qdrant_url):
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        embedder = FakeEmbedder(dim=64)
        sparse_embedder = FakeSparseEmbedder()
        registry = ToolRegistry([CalculatorTool(), CreateTicketTool()])
        llm = FakeLLM(responder=_ticket_responder)

        # Phase 1: Initial process submits /query and pauses at approval_gate
        engine1 = create_engine(async_url)
        sf1 = create_session_factory(engine1)
        qc1 = AsyncQdrantClient(url=qdrant_url, timeout=10)
        try:
            store1 = QdrantVectorStore(qc1)
            chunk_cfg = ChunkingConfigDTO(
                strategy=ChunkingStrategy.HEADING_AWARE,
                chunk_size_tokens=80,
                overlap_tokens=10,
            )
            async with sf1() as session:
                await IngestionService(
                    SqlAlchemyIngestionRepository(session),
                    corpora_root=FIXTURES_ROOT,
                ).ingest_corpus(IngestRequest(corpus="pg_sample", chunking=chunk_cfg))
                col = await IndexingService(
                    SqlAlchemyIndexRepository(session),
                    embedder,
                    store1,
                    sparse_embedder=sparse_embedder,
                ).index_corpus("pg_sample", chunk_cfg, rebuild=True)
                svc1 = QueryService(
                    agent_repo=SqlAlchemyAgentRepository(session),
                    index_repo=SqlAlchemyIndexRepository(session),
                    llm=llm,
                    dense_retriever=DenseRetriever(embedder, store1),
                    hybrid_retriever=HybridRetriever(embedder, sparse_embedder, store1),
                    default_dense_model=embedder.name,
                    tools=registry,
                )
                paused = await svc1.query(
                    QueryRequest(
                        query="Create a ticket for B-tree docs",
                        options=QueryOptions(mode=RetrievalMode.HYBRID, collection_name=col.name),
                    )
                )
                await session.commit()
            assert paused.status == AgentRunStatus.PENDING_APPROVAL
            assert paused.pending_approval is not None
            tc_id: UUID = paused.pending_approval.tool_call_id
        finally:
            await qc1.close()
            await engine1.dispose()

        # Phase 2: Simulated full restart with brand-new engine/session/Qdrant client
        engine2 = create_engine(async_url)
        sf2 = create_session_factory(engine2)
        qc2 = AsyncQdrantClient(url=qdrant_url, timeout=10)
        try:
            store2 = QdrantVectorStore(qc2)
            async with sf2() as session:
                approval_svc = ApprovalService(
                    agent_repo=SqlAlchemyAgentRepository(session),
                    llm=llm,
                    retriever=DenseRetriever(embedder, store2),
                    tools=registry,
                )
                resumed = await approval_svc.decide(
                    tc_id, ApprovalDecisionRequest(approved=True, decided_by="operator")
                )
                await session.commit()
            assert resumed.approval_status == ApprovalStatus.APPROVED
            assert resumed.answer.status == AgentRunStatus.ANSWERED

            async with sf2() as session:
                trace = await SqlAlchemyAgentRepository(session).get_run_trace(paused.run_id)
            assert trace is not None
            assert len(trace.tool_calls) == 1
            assert trace.tool_calls[0].approval_status == ApprovalStatus.APPROVED
            assert trace.tool_calls[0].result is not None
        finally:
            await qc2.close()
            await engine2.dispose()
