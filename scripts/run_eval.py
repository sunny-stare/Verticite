"""Run retrieval evaluation experiments (`make eval-smoke` or full Postgres/Qdrant)."""

from __future__ import annotations

import asyncio
import importlib
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from qdrant_client import AsyncQdrantClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from groundrag.config import Settings  # noqa: E402
from groundrag.db.session import create_engine, create_session_factory  # noqa: E402
from groundrag.embeddings.base import Embedder, FakeEmbedder  # noqa: E402
from groundrag.embeddings.st_embedder import SentenceTransformerEmbedder  # noqa: E402
from groundrag.evaluation.dataset import load_eval_dataset, load_experiment_config  # noqa: E402
from groundrag.evaluation.runner import EvalRunner  # noqa: E402
from groundrag.ingestion.pipeline import compute_chunking_config_hash  # noqa: E402
from groundrag.logging import configure_logging  # noqa: E402
from groundrag.repositories.eval_repo import SqlAlchemyEvalRepository  # noqa: E402
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository  # noqa: E402
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository  # noqa: E402
from groundrag.retrieval.dense import DenseRetriever  # noqa: E402
from groundrag.retrieval.qdrant_store import QdrantVectorStore  # noqa: E402
from groundrag.schemas.ingestion import IngestRequest  # noqa: E402
from groundrag.services.indexing_service import IndexingService  # noqa: E402
from groundrag.services.ingestion_service import IngestionService  # noqa: E402
from groundrag.services.retrieval_service import RetrievalService  # noqa: E402

if TYPE_CHECKING:
    from groundrag.schemas.eval import (
        EvalExperimentConfig,
        EvalRunSummary,
        LoadedEvalDataset,
    )

app = typer.Typer(add_completion=False)


async def _run_with_fakes(
    cfg: EvalExperimentConfig,
    dataset: LoadedEvalDataset,
) -> EvalRunSummary:
    fakes_mod = importlib.import_module("tests.fakes")
    ing_repo = fakes_mod.InMemoryIngestionRepository()
    idx_repo = fakes_mod.InMemoryIndexRepository(ing_repo)
    eval_repo = fakes_mod.InMemoryEvalRepository(ing_repo)
    embedder = FakeEmbedder(dim=64)
    store = fakes_mod.InMemoryVectorStore()

    await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
        IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
    )
    col = await IndexingService(idx_repo, embedder, store).index_corpus(cfg.corpus, cfg.chunking)
    retrieval_svc = RetrievalService(
        idx_repo,
        DenseRetriever(embedder, store),
        default_dense_model=embedder.name,
    )
    runner = EvalRunner(
        eval_repo,
        retrieval_svc,
        clock=lambda: datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
    )
    return await runner.run_retrieval_eval(dataset, cfg, collection_name=col.name)


async def _run_with_real_infra(
    cfg: EvalExperimentConfig,
    dataset: LoadedEvalDataset,
    settings: Settings,
) -> EvalRunSummary:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url,
        timeout=int(max(1.0, settings.health_check_timeout_s)),
        check_compatibility=False,
    )
    embedder: Embedder = (
        FakeEmbedder()
        if cfg.dense_model == "fake"
        else SentenceTransformerEmbedder(cfg.dense_model)
    )
    vector_store = QdrantVectorStore(qdrant_client)
    try:
        async with session_factory() as session:
            ing_repo = SqlAlchemyIngestionRepository(session)
            idx_repo = SqlAlchemyIndexRepository(session)
            eval_repo = SqlAlchemyEvalRepository(session)

            await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
                IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
            )
            cfg_hash = compute_chunking_config_hash(cfg.chunking)
            cfg_id = await idx_repo.get_chunking_config_id(cfg_hash)
            col = await idx_repo.get_ready_collection(dense_model=embedder.name)
            if col is None or cfg_id is None or col.chunking_config_id != cfg_id:
                col = await IndexingService(idx_repo, embedder, vector_store).index_corpus(
                    cfg.corpus,
                    cfg.chunking,
                )
            retrieval_svc = RetrievalService(
                idx_repo,
                DenseRetriever(embedder, vector_store),
                default_dense_model=embedder.name,
            )
            summary = await EvalRunner(eval_repo, retrieval_svc).run_retrieval_eval(
                dataset,
                cfg,
                collection_name=col.name,
            )
            await session.commit()
            return summary
    finally:
        await qdrant_client.close()
        await engine.dispose()


@app.command()
def main(
    experiment: Annotated[Path, typer.Option("--experiment", help="Path to experiment YAML")],
    fakes: Annotated[bool, typer.Option("--fakes", help="Run in-memory with FakeEmbedder")] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional JSON output path"),
    ] = None,
) -> None:
    """Execute an evaluation experiment and output the persisted summary JSON."""
    settings = Settings()
    configure_logging(
        log_level=settings.log_level,
        environment=settings.environment,
        stream=sys.stderr,
    )
    cfg = load_experiment_config(experiment)
    dataset = load_eval_dataset(
        Path(cfg.dataset_path),
        name=cfg.dataset_name,
        version=cfg.dataset_version,
    )
    summary = (
        asyncio.run(_run_with_fakes(cfg, dataset))
        if fakes
        else asyncio.run(_run_with_real_infra(cfg, dataset, settings))
    )
    rendered = summary.model_dump_json(indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    typer.echo(rendered)


if __name__ == "__main__":
    app()
