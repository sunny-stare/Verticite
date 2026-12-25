"""Unit tests for sparse embeddings, RRF fusion, CrossEncoder/Fake reranking, and reporting."""

from __future__ import annotations

import importlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient, models
from scripts.build_report import build_report_rows

from groundrag.api.app import create_app
from groundrag.api.deps import get_retrieval_service
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder, collection_name_for
from groundrag.embeddings.sparse import FastEmbedSparseEmbedder
from groundrag.errors import DomainValidationError
from groundrag.evaluation.report import render_csv, render_markdown_table, row_from_stored_run
from groundrag.retrieval.base import ChunkVectorPoint
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.retrieval.rerank import CrossEncoderReranker, FakeReranker, finalize_reranked
from groundrag.schemas.eval import (
    BootstrapCI,
    EvalAggregateMetrics,
    StoredEvalRunRow,
)
from groundrag.schemas.ingestion import ChunkingConfigDTO, ChunkingStrategy, DocType, IngestRequest
from groundrag.schemas.retrieval import (
    RetrievalConfig,
    RetrievalFilters,
    RetrievalStage,
    RetrievedChunk,
)
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.retrieval_service import RetrievalService
from tests.fakes import InMemoryIndexRepository, InMemoryIngestionRepository, InMemoryVectorStore

if TYPE_CHECKING:
    from collections.abc import Sequence


def _make_chunk(
    chunk_id: UUID | None = None,
    *,
    text: str = "PostgreSQL B-tree index",
    score: float = 0.5,
    rank: int = 1,
    stage: RetrievalStage = RetrievalStage.DENSE,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id or uuid4(),
        document_id=uuid4(),
        score=score,
        rank=rank,
        stage=stage,
        text=text,
        document_title="Indexes",
        section_path=("11.2",),
        source_uri="corpus://pg/indexes.html",
    )


def test_reciprocal_rank_fusion_ordering_and_tiebreak() -> None:
    id_a = UUID("00000000-0000-0000-0000-000000000001")
    id_b = UUID("00000000-0000-0000-0000-000000000002")
    id_c = UUID("00000000-0000-0000-0000-000000000003")

    dense = [
        _make_chunk(id_a, rank=1, stage=RetrievalStage.DENSE),
        _make_chunk(id_b, rank=2, stage=RetrievalStage.DENSE),
    ]
    sparse = [
        _make_chunk(id_b, rank=1, stage=RetrievalStage.SPARSE),
        _make_chunk(id_c, rank=2, stage=RetrievalStage.SPARSE),
    ]

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=3)
    # id_b appears in both (1/62 + 1/61); id_a (1/61) beats id_c (1/62)
    assert [c.chunk_id for c in fused] == [id_b, id_a, id_c]
    assert [c.rank for c in fused] == [1, 2, 3]
    assert all(c.stage == RetrievalStage.FUSED for c in fused)
    assert fused[0].score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))
    assert reciprocal_rank_fusion([dense], top_k=0) == []


def test_reranker_truncates_and_orders_descending() -> None:
    c1 = _make_chunk(text="VACUUM reclaims dead tuples", score=0.2)
    c2 = _make_chunk(text="MVCC snapshot visibility rules", score=0.9)
    c3 = _make_chunk(text="VACUUM FREEZE avoids wraparound", score=0.4)

    reranker = FakeReranker()
    out = reranker.rerank("VACUUM dead tuples", [c1, c2, c3], top_k=2)
    assert len(out) == 2
    assert out[0].chunk_id == c1.chunk_id
    assert out[0].rank == 1
    assert out[1].rank == 2
    assert all(c.stage == RetrievalStage.RERANKED for c in out)
    assert finalize_reranked([c1], [0.5], top_k=0) == []

    with pytest.raises(ValueError, match="lengths must match"):
        finalize_reranked([c1, c2], [0.5], top_k=1)


def test_cross_encoder_and_fastembed_lazy_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []

    class _FakeCrossEncoder:
        def __init__(self, model_name_or_path: str, *, local_files_only: bool = False) -> None:
            loaded.append(f"ce:{model_name_or_path}:{local_files_only}")

        def predict(self, sentences: list[tuple[str, str]]) -> Sequence[float]:
            return [0.1 if "miss" in text else 0.9 for _, text in sentences]

    class _FakeSparseModel:
        def __init__(self, *, model_name: str) -> None:
            loaded.append(f"sparse:{model_name}")

        def embed(self, texts: list[str]) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    indices=np.array([1, 4], dtype=np.int64),
                    values=np.array([0.8, 1.2], dtype=np.float32),
                )
                for _ in texts
            ]

        def query_embed(self, text: str) -> list[SimpleNamespace]:
            del text
            return [
                SimpleNamespace(
                    indices=np.array([4], dtype=np.int64),
                    values=np.array([1.5], dtype=np.float32),
                )
            ]

    def _fake_import(name: str) -> SimpleNamespace:
        if name == "sentence_transformers":
            return SimpleNamespace(CrossEncoder=_FakeCrossEncoder)
        return SimpleNamespace(SparseTextEmbedding=_FakeSparseModel)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    ce = CrossEncoderReranker("BAAI/bge-reranker-base", local_files_only=True)
    sp = FastEmbedSparseEmbedder("Qdrant/bm25")
    assert loaded == []
    assert ce.name == "BAAI/bge-reranker-base"
    assert sp.name == "Qdrant/bm25"

    assert sp.embed_documents([]) == []
    doc_vecs = sp.embed_documents(["hello world"])
    q_vec = sp.embed_query("world")
    assert doc_vecs[0].indices == (1, 4)
    assert q_vec.indices == (4,)

    c_hit = _make_chunk(text="target passage")
    c_miss = _make_chunk(text="miss passage")
    reranked = ce.rerank("target", [c_miss, c_hit], top_k=1)
    assert len(reranked) == 1
    assert reranked[0].chunk_id == c_hit.chunk_id
    assert loaded == ["sparse:Qdrant/bm25", "ce:BAAI/bge-reranker-base:True"]


def test_fake_sparse_embedder_and_collection_naming() -> None:
    sp = FakeSparseEmbedder()
    assert sp.embed_query("").indices == ()
    vec = sp.embed_query("btree index btree")
    assert len(vec.indices) == 2
    assert collection_name_for("12345678abcd", "BAAI/bge-small-en-v1.5", "Qdrant/bm25") == (
        "chunks__12345678__baai_bge_small_en_v1_5__qdrant_bm25"
    )


async def test_qdrant_vector_store_hybrid_and_sparse_upsert() -> None:
    calls: list[dict[str, object]] = []
    cid = uuid4()
    did = uuid4()

    class _FakeQdrantClient:
        async def collection_exists(self, name: str) -> bool:
            del name
            return False

        async def create_collection(self, **kwargs: object) -> None:
            calls.append(dict(kwargs))

        async def create_payload_index(self, **kwargs: object) -> None:
            del kwargs

        async def upsert(self, **kwargs: object) -> None:
            calls.append(dict(kwargs))

        async def query_points(self, **kwargs: object) -> SimpleNamespace:
            calls.append(dict(kwargs))
            return SimpleNamespace(
                points=[
                    models.ScoredPoint(
                        id=str(cid),
                        version=1,
                        score=0.032,
                        payload={
                            "document_id": str(did),
                            "text": "Hash index doc",
                            "title": "Indexes",
                            "section_path": ["11.2"],
                            "source_uri": "corpus://pg/indexes.html",
                        },
                    )
                ]
            )

    store = QdrantVectorStore(cast("AsyncQdrantClient", _FakeQdrantClient()))
    await store.ensure_collection("col_hyb", 4, sparse=True)
    assert isinstance(calls[0]["vectors_config"], dict)
    assert isinstance(calls[0]["sparse_vectors_config"], dict)

    sparse_vec = FakeSparseEmbedder().embed_query("hash index")

    await store.upsert_chunks(
        "col_hyb",
        [
            ChunkVectorPoint(
                chunk_id=cid,
                document_id=did,
                vector=[0.1, 0.2, 0.3, 0.4],
                sparse_vector=sparse_vec,
                corpus="pg",
                doc_type=DocType.HTML,
                title="Indexes",
                source_uri="corpus://pg/indexes.html",
                text="Hash index doc",
                section_path=("11.2",),
            )
        ],
    )
    out = await store.search_hybrid(
        "col_hyb",
        [0.1, 0.2, 0.3, 0.4],
        sparse_vec,
        top_k=5,
        k_prefetch=20,
        filters=RetrievalFilters(),
    )
    assert len(out) == 1
    assert out[0].stage == RetrievalStage.FUSED


async def test_hybrid_retriever_api_and_validation_failures() -> None:
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    dense = FakeEmbedder(dim=32)
    sparse = FakeSparseEmbedder()
    reranker = FakeReranker()
    store = InMemoryVectorStore()

    chunk_cfg = ChunkingConfigDTO(
        strategy=ChunkingStrategy.HEADING_AWARE,
        chunk_size_tokens=50,
        overlap_tokens=10,
    )
    await IngestionService(ing_repo, corpora_root=Path("tests/fixtures/docs")).ingest_corpus(
        IngestRequest(corpus="pg_sample", chunking=chunk_cfg)
    )
    await IndexingService(
        idx_repo,
        dense,
        store,
        sparse_embedder=sparse,
    ).index_corpus("pg_sample", chunk_cfg)

    hyb_ret = HybridRetriever(dense, sparse, store, reranker=reranker)
    dense_ret = DenseRetriever(dense, store, reranker=reranker)
    svc = RetrievalService(
        idx_repo,
        dense_ret,
        hybrid_retriever=hyb_ret,
        default_dense_model=dense.name,
    )

    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    app.dependency_overrides[get_retrieval_service] = lambda: svc

    with TestClient(app) as client:
        hyb_resp = client.post(
            "/api/v1/retrieve",
            json={
                "query": "bitmap index scan",
                "top_k": 2,
                "k_prefetch": 10,
                "mode": "hybrid",
                "rerank": True,
            },
        )
        assert hyb_resp.status_code == 200
        body = hyb_resp.json()
        assert len(body["results"]) == 2
        assert body["results"][0]["stage"] == "reranked"

        bad_svc = RetrievalService(
            idx_repo,
            DenseRetriever(dense, store),
            hybrid_retriever=None,
            default_dense_model=dense.name,
        )
        app.dependency_overrides[get_retrieval_service] = lambda: bad_svc
        fail_hyb = client.post(
            "/api/v1/retrieve",
            json={"query": "bitmap index scan", "mode": "hybrid"},
        )
        assert fail_hyb.status_code == 422
        assert fail_hyb.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)

    with pytest.raises(DomainValidationError, match="no reranker"):
        await DenseRetriever(dense, store).retrieve(
            "bitmap",
            RetrievalConfig(collection_name="x", rerank=True),
        )


def test_build_report_renders_markdown_and_csv() -> None:
    ci = BootstrapCI(mean=0.8, ci_low=0.7, ci_high=0.9)
    metrics = EvalAggregateMetrics(
        question_count=10,
        answerable_count=8,
        unanswerable_count=2,
        recall_at_k={"1": ci, "3": ci, "5": ci, "10": ci},
        hit_rate_at_k={"1": ci, "3": ci, "5": ci, "10": ci},
        mrr=ci,
        ndcg_at_k={"10": ci},
        latency_p50_ms=12.0,
        latency_p95_ms=25.0,
    )
    r1 = StoredEvalRunRow(
        run_id=uuid4(),
        experiment_name="exp_a",
        dataset_name="pg16-docs",
        dataset_version="1.0.0",
        git_sha="abc1234",
        config={
            "chunking": {
                "strategy": "heading_aware",
                "chunk_size_tokens": 400,
                "overlap_tokens": 50,
            },
            "dense_model": "BAAI/bge-small-en-v1.5",
            "sparse_model": "Qdrant/bm25",
            "retrieval_mode": "hybrid",
            "rerank": False,
            "top_k": 10,
        },
        metrics=metrics,
        started_at=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
    )
    rows = build_report_rows([r1, r1], latest_per_experiment=True)
    assert len(rows) == 1
    assert rows[0] == row_from_stored_run(r1)
    md = render_markdown_table(rows)
    csv_text = render_csv(rows)
    assert "exp_a" in md
    assert "Qdrant/bm25" in md
    assert "hybrid" in md
    assert "experiment_name,dataset_version" in csv_text
    assert "exp_a,1.0.0" in csv_text

    k5_metrics = metrics.model_copy(
        update={
            "recall_at_k": {"1": ci, "3": ci, "5": ci},
            "ndcg_at_k": {"5": ci},
        }
    )
    k5_row = row_from_stored_run(r1.model_copy(update={"metrics": k5_metrics}))
    assert k5_row.recall_at_10 is None
    assert k5_row.ndcg_at_10 is None
    assert k5_row.ndcg_at_5 == 0.8
    assert "| - | 0.800 | 0.800 |" in render_markdown_table([k5_row])
