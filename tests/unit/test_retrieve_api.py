"""Unit tests for `POST /api/v1/retrieve` endpoint and validation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from groundrag.api.app import create_app
from groundrag.api.deps import get_retrieval_service
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder
from groundrag.retrieval.dense import DenseRetriever
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, IngestRequest
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.retrieval_service import RetrievalService
from tests.fakes import InMemoryIndexRepository, InMemoryIngestionRepository, InMemoryVectorStore


async def test_post_retrieve_returns_results_and_rejects_unknown_filter() -> None:
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    embedder = FakeEmbedder(dim=32)
    store = InMemoryVectorStore()

    chunk_cfg = ChunkingConfigDTO(
        strategy=ChunkingStrategy.HEADING_AWARE,
        chunk_size_tokens=50,
        overlap_tokens=10,
    )
    await IngestionService(ing_repo, corpora_root=Path("tests/fixtures/docs")).ingest_corpus(
        IngestRequest(corpus="pg_sample", chunking=chunk_cfg)
    )
    await IndexingService(idx_repo, embedder, store).index_corpus("pg_sample", chunk_cfg)

    ret_svc = RetrievalService(
        idx_repo,
        DenseRetriever(embedder, store),
        default_dense_model=embedder.name,
    )
    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    app.dependency_overrides[get_retrieval_service] = lambda: ret_svc

    with TestClient(app) as client:
        ok = client.post(
            "/api/v1/retrieve",
            json={
                "query": "bitmap index scan",
                "top_k": 3,
                "mode": "dense",
                "filters": {"doc_type": ["markdown"]},
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert len(body["results"]) >= 1
        assert "latency_ms" in body
        assert "embed_latency_ms" in body
        assert "search_latency_ms" in body

        bad = client.post(
            "/api/v1/retrieve",
            json={
                "query": "bitmap index scan",
                "filters": {"forbidden_filter_key": ["x"]},
            },
        )
        assert bad.status_code == 422
        assert bad.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
