"""Typer CLI entrypoints (`groundrag ingest`, ...)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer

from groundrag.config import Settings
from groundrag.db.session import create_engine, create_session_factory
from groundrag.logging import configure_logging
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.schemas.ingestion import (
    ChunkingConfigDTO,
    ChunkingStrategy,
    IngestionJobResponse,
    IngestRequest,
)
from groundrag.services.ingestion_service import IngestionService

app = typer.Typer(name="groundrag", help="Agentic RAG Knowledge Assistant CLI.")


async def run_ingest_command(request: IngestRequest, settings: Settings) -> IngestionJobResponse:
    """Execute ingestion against PostgreSQL using application settings."""
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        async with session_factory() as session:
            service = IngestionService(
                SqlAlchemyIngestionRepository(session),
                corpora_root=Path(settings.corpora_dir),
            )
            result = await service.ingest_corpus(request)
            await session.commit()
            return result
    finally:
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
    rebuild: Annotated[bool, typer.Option("--rebuild", help="Rebuild downstream indexes")] = False,
) -> None:
    """Ingest a corpus into PostgreSQL with provenance and deduplication."""
    settings = Settings()
    configure_logging(log_level=settings.log_level, environment=settings.environment)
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
