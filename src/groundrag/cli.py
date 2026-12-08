"""Typer CLI entrypoints (`groundrag ingest`, ...)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Annotated

import typer
from qdrant_client import AsyncQdrantClient

from groundrag.config import Settings
from groundrag.db.session import create_engine, create_session_factory
from groundrag.embeddings.base import Embedder, FakeEmbedder, FakeSparseEmbedder, SparseEmbedder
from groundrag.embeddings.sparse import FastEmbedSparseEmbedder
from groundrag.embeddings.st_embedder import SentenceTransformerEmbedder
from groundrag.logging import configure_logging
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.schemas.ingestion import (
    ChunkingConfigDTO,
    ChunkingStrategy,
    IngestionJobResponse,
    IngestRequest,
)
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService

app = typer.Typer(name="groundrag", help="Agentic RAG Knowledge Assistant CLI.")


def _build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_model == "fake":
        return FakeEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model)


def _build_sparse_embedder(settings: Settings) -> SparseEmbedder | None:
    if not settings.sparse_embedding_model:
        return None
    if settings.embedding_model == "fake" or settings.sparse_embedding_model == "fake":
        return FakeSparseEmbedder()
    return FastEmbedSparseEmbedder(settings.sparse_embedding_model)


async def run_ingest_command(
    request: IngestRequest,
    settings: Settings,
) -> IngestionJobResponse:
    """Execute ingestion (and vector indexing / `--rebuild`) using application settings."""
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url,
        timeout=int(max(1.0, settings.health_check_timeout_s)),
        check_compatibility=False,
    )
    try:
        embedder = _build_embedder(settings)
        sparse_embedder = _build_sparse_embedder(settings)
        vector_store = QdrantVectorStore(qdrant_client)
        corpus_dir = Path(settings.corpora_dir) / request.corpus
        async with session_factory() as session:
            job: IngestionJobResponse | None = None
            if not request.rebuild or corpus_dir.is_dir():
                service = IngestionService(
                    SqlAlchemyIngestionRepository(session),
                    corpora_root=Path(settings.corpora_dir),
                )
                job = await service.ingest_corpus(request)

            indexer = IndexingService(
                SqlAlchemyIndexRepository(session),
                embedder,
                vector_store,
                sparse_embedder=sparse_embedder,
            )
            await indexer.index_corpus(
                request.corpus if corpus_dir.is_dir() else None,
                request.chunking,
                rebuild=request.rebuild,
            )
            await session.commit()
            if job is not None:
                return job
            raise typer.Exit(code=0)
    finally:
        await qdrant_client.close()
        await engine.dispose()


@app.command()
def ingest(
    corpus: Annotated[str, typer.Option(help="Corpus directory name under corpora/")] = "pg16-docs",
    strategy: Annotated[
        ChunkingStrategy,
        typer.Option(help="Chunking strategy"),
    ] = ChunkingStrategy.HEADING_AWARE,
    chunk_size: Annotated[int, typer.Option(help="Target chunk size in tokens")] = 400,
    overlap: Annotated[int, typer.Option(help="Overlap between chunks in tokens")] = 50,
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Rebuild Qdrant from Postgres"),
    ] = False,
) -> None:
    """Ingest a corpus into PostgreSQL and embed/index chunks into Qdrant."""
    settings = Settings()
    configure_logging(
        log_level=settings.log_level,
        environment=settings.environment,
        stream=sys.stderr,
    )
    request = IngestRequest(
        corpus=corpus,
        chunking=ChunkingConfigDTO(
            strategy=strategy,
            chunk_size_tokens=chunk_size,
            overlap_tokens=overlap,
        ),
        rebuild=rebuild,
    )
    job = asyncio.run(run_ingest_command(request, settings))
    typer.echo(job.model_dump_json(indent=2))
