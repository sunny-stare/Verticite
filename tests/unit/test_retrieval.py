"""Unit tests for M3 filters, QdrantVectorStore, DenseRetriever, Indexing & Retrieval services."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from groundrag.embeddings.base import FakeEmbedder
from groundrag.errors import DependencyUnavailableError, NotFoundError
from groundrag.retrieval.base import ChunkVectorPoint
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.filters import build_qdrant_filter, build_section_prefixes
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, DocType, IngestRequest
from groundrag.schemas.retrieval import (
    DateRangeFilter,
    RetrievalConfig,
    RetrievalFilters,
    RetrieveRequest,
)
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.retrieval_service import RetrievalService
from tests.fakes import InMemoryIndexRepository, InMemoryIngestionRepository, InMemoryVectorStore


def test_build_section_prefixes_and_filters() -> None:
    assert build_section_prefixes(()) == []
    assert build_section_prefixes(("Chapter 11", "11.2 Index Types")) == [
        "Chapter 11",
        "Chapter 11 > 11.2 Index Types",
        "Chapter 11/11.2 Index Types",
    ]
    assert build_qdrant_filter(RetrievalFilters()) is None

    flt = build_qdrant_filter(
        RetrievalFilters(
            corpus=["pg_sample"],
            doc_type=[DocType.MARKDOWN],
            version_label=["16"],
            section_path="Chapter 11",
            published_at=DateRangeFilter(gte=date(2026, 1, 1), lte=date(2026, 12, 31)),
        )
    )
    assert flt is not None
    assert isinstance(flt.must, list)
    assert len(flt.must) == 5


def test_filters_and_date_range_reject_invalid_inputs() -> None:
    with pytest.raises(ValidationError):
        RetrievalFilters.model_validate({"unknown_key": ["x"]})
    with pytest.raises(ValidationError):
        DateRangeFilter(gte=date(2026, 5, 2), lte=date(2026, 5, 1))


async def test_qdrant_vector_store_operations_and_error_mapping() -> None:
    calls: list[str] = []
    chunk_id = uuid4()
    doc_id = uuid4()

    class _FakeQdrantClient:
        async def collection_exists(self, name: str) -> bool:
            calls.append(f"exists:{name}")
            return True

        async def delete_collection(self, name: str) -> None:
            calls.append(f"delete:{name}")

        async def create_collection(self, **kwargs: object) -> None:
            calls.append(f"create:{kwargs['collection_name']}")

        async def create_payload_index(self, **kwargs: object) -> None:
            calls.append(f"index:{kwargs['field_name']}")

        async def upsert(self, **kwargs: object) -> None:
            pts = cast("list[models.PointStruct]", kwargs["points"])
            calls.append(f"upsert:{len(pts)}")

        async def query_points(self, **kwargs: object) -> SimpleNamespace:
            del kwargs
            return SimpleNamespace(
                points=[
                    models.ScoredPoint(
                        id=str(chunk_id),
                        version=1,
                        score=0.95,
                        payload={
                            "document_id": str(doc_id),
                            "text": "Bitmap scan text",
                            "title": "Index Types",
                            "section_path": ["Chapter 11"],
                            "source_uri": "corpus://pg/indexes.md",
                            "page_start": None,
                            "page_end": None,
                        },
                    )
                ]
            )

    store = QdrantVectorStore(cast("AsyncQdrantClient", _FakeQdrantClient()))
    await store.ensure_collection("col_1", 4, recreate=True)
    assert "delete:col_1" in calls
    assert "create:col_1" in calls

    upserted = await store.upsert_chunks(
        "col_1",
        [
            ChunkVectorPoint(
                chunk_id=chunk_id,
                document_id=doc_id,
                vector=[0.1, 0.2, 0.3, 0.4],
                corpus="pg",
                doc_type=DocType.MARKDOWN,
                title="Index Types",
                source_uri="corpus://pg/indexes.md",
                text="Bitmap scan text",
                section_path=("Chapter 11",),
            )
        ],
    )
    assert upserted == 1
    results = await store.search_dense(
        "col_1",
        [0.1, 0.2, 0.3, 0.4],
        top_k=5,
        filters=RetrievalFilters(),
    )
    assert len(results) == 1
    assert results[0].chunk_id == chunk_id
    assert results[0].rank == 1

    class _MissingClient:
        async def query_points(self, **kwargs: object) -> None:
            del kwargs
            raise UnexpectedResponse(404, "Not Found", b"", httpx.Headers())

    bad_store = QdrantVectorStore(cast("AsyncQdrantClient", _MissingClient()))
    with pytest.raises(NotFoundError):
        await bad_store.search_dense("missing", [0.1], top_k=5, filters=RetrievalFilters())

    class _DownClient:
        async def query_points(self, **kwargs: object) -> None:
            del kwargs
            raise httpx.ConnectError("down")

    down_store = QdrantVectorStore(cast("AsyncQdrantClient", _DownClient()))
    with pytest.raises(DependencyUnavailableError):
        await down_store.search_dense("col_1", [0.1], top_k=5, filters=RetrievalFilters())


async def test_indexing_rebuild_and_dense_retrieval_pipeline() -> None:
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    embedder = FakeEmbedder(dim=32)
    store = InMemoryVectorStore()

    ing_svc = IngestionService(ing_repo, corpora_root=Path("tests/fixtures/docs"))
    chunk_cfg = ChunkingConfigDTO(
        strategy=ChunkingStrategy.HEADING_AWARE,
        chunk_size_tokens=50,
        overlap_tokens=10,
    )
    await ing_svc.ingest_corpus(IngestRequest(corpus="pg_sample", chunking=chunk_cfg))

    indexer = IndexingService(
        idx_repo,
        embedder,
        store,
        clock=lambda: datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
    )
    col = await indexer.index_corpus("pg_sample", chunk_cfg)
    assert col.chunk_count > 0
    mapping_first = sorted(store.collections[col.name].keys())

    col_rebuilt = await indexer.index_corpus("pg_sample", chunk_cfg, rebuild=True)
    mapping_rebuilt = sorted(store.collections[col_rebuilt.name].keys())
    assert mapping_first == mapping_rebuilt

    retriever = DenseRetriever(embedder, store)
    ret_svc = RetrievalService(idx_repo, retriever, default_dense_model=embedder.name)
    resp = await ret_svc.retrieve(
        RetrieveRequest(
            query="bitmap index scan",
            top_k=3,
            filters=RetrievalFilters(doc_type=[DocType.MARKDOWN]),
        )
    )
    assert len(resp.results) >= 1
    assert all(r.source_uri.endswith(".md") for r in resp.results)
    assert resp.embed_latency_ms >= 0
    assert resp.search_latency_ms >= 0

    direct = await retriever.retrieve(
        "bitmap",
        RetrievalConfig(collection_name=col.name, top_k=2),
    )
    assert len(direct) <= 2

    with pytest.raises(NotFoundError):
        await indexer.index_corpus(
            "pg_sample",
            ChunkingConfigDTO(chunk_size_tokens=999, overlap_tokens=0),
        )
    with pytest.raises(NotFoundError):
        await ret_svc.retrieve(RetrieveRequest(query="test", collection_name="missing_collection"))
