"""Integration test persisting EvalDataset, EvalQuestions, EvalRun, and EvalResult in Postgres."""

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
from sqlalchemy import text
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer

from groundrag.db.session import create_engine, create_session_factory
from groundrag.embeddings.base import FakeEmbedder
from groundrag.evaluation.dataset import load_eval_dataset, load_experiment_config
from groundrag.evaluation.runner import EvalRunner
from groundrag.repositories.eval_repo import SqlAlchemyEvalRepository
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.schemas.eval import EvalRunStatus
from groundrag.schemas.ingestion import IngestRequest
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.retrieval_service import RetrievalService

if TYPE_CHECKING:
    from collections.abc import Iterator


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
async def test_eval_runner_persists_run_and_results_in_postgres() -> None:
    with _infra_urls() as (async_url, qdrant_url):
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", async_url)
        await anyio.to_thread.run_sync(command.upgrade, alembic_cfg, "head")

        engine = create_engine(async_url)
        session_factory = create_session_factory(engine)
        qdrant_client = AsyncQdrantClient(url=qdrant_url, timeout=10, check_compatibility=False)
        embedder = FakeEmbedder(dim=64)
        store = QdrantVectorStore(qdrant_client)

        try:
            cfg = load_experiment_config(Path("eval/experiments/smoke.yaml"))
            dataset = load_eval_dataset(
                Path(cfg.dataset_path),
                name=cfg.dataset_name,
                version=cfg.dataset_version,
            )
            async with session_factory() as session:
                ing_repo = SqlAlchemyIngestionRepository(session)
                idx_repo = SqlAlchemyIndexRepository(session)
                eval_repo = SqlAlchemyEvalRepository(session)

                await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
                    IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
                )
                col = await IndexingService(idx_repo, embedder, store).index_corpus(
                    cfg.corpus,
                    cfg.chunking,
                    rebuild=True,
                )
                ret_svc = RetrievalService(
                    idx_repo,
                    DenseRetriever(embedder, store),
                    default_dense_model=embedder.name,
                )
                summary = await EvalRunner(eval_repo, ret_svc).run_retrieval_eval(
                    dataset,
                    cfg,
                    collection_name=col.name,
                )
                await session.commit()

                fetched = await eval_repo.get_eval_run(summary.run_id)
                assert fetched is not None
                assert fetched.run_id == summary.run_id
                assert fetched.status == EvalRunStatus.COMPLETED
                assert fetched.metrics is not None
                assert fetched.metrics.question_count == 10

                run_cnt = int(
                    (await session.execute(text("SELECT count(*) FROM eval_runs"))).scalar_one()
                )
                res_cnt = int(
                    (await session.execute(text("SELECT count(*) FROM eval_results"))).scalar_one()
                )
            assert summary.status == EvalRunStatus.COMPLETED
            assert run_cnt >= 1
            assert res_cnt >= 10
        finally:
            await qdrant_client.close()
            await engine.dispose()
