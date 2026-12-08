"""Unit and determinism tests for EvalRunner."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from groundrag.embeddings.base import FakeEmbedder
from groundrag.evaluation.dataset import load_eval_dataset, load_experiment_config
from groundrag.evaluation.runner import EvalRunner
from groundrag.retrieval.dense import DenseRetriever
from groundrag.schemas.ingestion import IngestRequest
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.retrieval_service import RetrievalService
from tests.fakes import (
    InMemoryEvalRepository,
    InMemoryIndexRepository,
    InMemoryIngestionRepository,
    InMemoryVectorStore,
)


async def _run_smoke_once() -> tuple[dict[str, object], list[tuple[str, float, float]]]:
    cfg = load_experiment_config(Path("eval/experiments/smoke.yaml"))
    dataset = load_eval_dataset(
        Path(cfg.dataset_path),
        name=cfg.dataset_name,
        version=cfg.dataset_version,
    )
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    eval_repo = InMemoryEvalRepository(ing_repo)
    embedder = FakeEmbedder(dim=64)
    store = InMemoryVectorStore()

    await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
        IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
    )
    col = await IndexingService(idx_repo, embedder, store).index_corpus(cfg.corpus, cfg.chunking)
    ret_svc = RetrievalService(
        idx_repo,
        DenseRetriever(embedder, store),
        default_dense_model=embedder.name,
    )
    runner = EvalRunner(
        eval_repo,
        ret_svc,
        clock=lambda: datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        git_sha_provider=lambda: "deadbee",
    )
    summary = await runner.run_retrieval_eval(dataset, cfg, collection_name=col.name)
    metrics_dict = summary.metrics.model_dump(mode="json")
    metrics_dict.pop("latency_p50_ms", None)
    metrics_dict.pop("latency_p95_ms", None)
    per_q = [(r.qid, r.mrr, r.ndcg) for r in summary.results]
    return metrics_dict, per_q


async def test_eval_runner_is_deterministic_with_fixed_seed() -> None:
    m1, q1 = await _run_smoke_once()
    m2, q2 = await _run_smoke_once()
    assert m1 == m2
    assert q1 == q2
    assert m1["question_count"] == 10
    assert m1["answerable_count"] == 8
    assert m1["unanswerable_count"] == 2
