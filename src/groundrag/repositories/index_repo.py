"""Repository protocol and SQLAlchemy async implementation for vector index metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from sqlalchemy import select, update

from groundrag.db.models.ingestion import (
    Chunk,
    ChunkingConfig,
    Corpus,
    Document,
    IndexCollection,
)
from groundrag.schemas.ingestion import IngestStatus
from groundrag.schemas.retrieval import ChunkForIndexing, CollectionStatus, IndexCollectionDTO

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession


class IndexRepository(Protocol):
    """Persistence contract for Postgres-backed vector index metadata and source chunks."""

    async def get_chunking_config_id(self, config_hash: str) -> UUID | None:
        """Return chunking_configs UUID matching `config_hash`, if present."""
        ...

    async def list_indexable_chunks(
        self,
        corpus_name: str | None,
        chunking_config_id: UUID,
    ) -> list[ChunkForIndexing]:
        """Return non-duplicate chunks ordered deterministically for indexing."""
        ...

    async def upsert_index_collection(
        self,
        *,
        name: str,
        chunking_config_id: UUID,
        dense_model: str,
        dense_dim: int,
        sparse_model: str | None,
        chunk_count: int,
        status: CollectionStatus,
        built_at: datetime,
    ) -> IndexCollectionDTO:
        """Create or update an `index_collections` row by collection name."""
        ...

    async def mark_documents_indexed(self, document_ids: Sequence[UUID]) -> None:
        """Mark processed documents as INDEXED."""
        ...

    async def get_ready_collection(
        self,
        *,
        collection_name: str | None = None,
        dense_model: str | None = None,
        require_sparse: bool = False,
    ) -> IndexCollectionDTO | None:
        """Return a READY collection matching criteria (latest first)."""
        ...


def _to_dto(row: IndexCollection) -> IndexCollectionDTO:
    return IndexCollectionDTO(
        id=row.id,
        name=row.name,
        chunking_config_id=row.chunking_config_id,
        dense_model=row.dense_model,
        dense_dim=row.dense_dim,
        sparse_model=row.sparse_model,
        chunk_count=row.chunk_count,
        built_at=row.built_at,
        status=row.status,
    )


class SqlAlchemyIndexRepository:
    """Async PostgreSQL implementation of `IndexRepository`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_chunking_config_id(self, config_hash: str) -> UUID | None:
        """Return chunking_configs UUID matching `config_hash`, if present."""
        stmt = select(ChunkingConfig.id).where(ChunkingConfig.config_hash == config_hash)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_indexable_chunks(
        self,
        corpus_name: str | None,
        chunking_config_id: UUID,
    ) -> list[ChunkForIndexing]:
        """Return non-duplicate chunks ordered deterministically for indexing."""
        stmt = (
            select(
                Chunk.id,
                Chunk.document_id,
                Corpus.name,
                Document.doc_type,
                Document.title,
                Document.source_uri,
                Chunk.text,
                Chunk.section_path,
                Chunk.page_start,
                Chunk.page_end,
                Document.published_at,
                Document.version_label,
            )
            .join(Document, Chunk.document_id == Document.id)
            .join(Corpus, Document.corpus_id == Corpus.id)
            .where(
                Chunk.chunking_config_id == chunking_config_id,
                Chunk.is_duplicate_of.is_(None),
            )
            .order_by(Corpus.name.asc(), Document.source_uri.asc(), Chunk.chunk_index.asc())
        )
        if corpus_name is not None:
            stmt = stmt.where(Corpus.name == corpus_name)

        rows = (await self._session.execute(stmt)).all()
        return [
            ChunkForIndexing(
                chunk_id=r[0],
                document_id=r[1],
                corpus=r[2],
                doc_type=r[3],
                title=r[4],
                source_uri=r[5],
                text=r[6],
                section_path=tuple(r[7]),
                page_start=r[8],
                page_end=r[9],
                published_at=r[10],
                version_label=r[11],
            )
            for r in rows
        ]

    async def upsert_index_collection(
        self,
        *,
        name: str,
        chunking_config_id: UUID,
        dense_model: str,
        dense_dim: int,
        sparse_model: str | None,
        chunk_count: int,
        status: CollectionStatus,
        built_at: datetime,
    ) -> IndexCollectionDTO:
        """Create or update an `index_collections` row by collection name."""
        stmt = select(IndexCollection).where(IndexCollection.name == name)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            row = IndexCollection(
                name=name,
                chunking_config_id=chunking_config_id,
                dense_model=dense_model,
                dense_dim=dense_dim,
                sparse_model=sparse_model,
                chunk_count=chunk_count,
                status=status,
                built_at=built_at,
            )
            self._session.add(row)
        else:
            row.chunking_config_id = chunking_config_id
            row.dense_model = dense_model
            row.dense_dim = dense_dim
            row.sparse_model = sparse_model
            row.chunk_count = chunk_count
            row.status = status
            row.built_at = built_at
        await self._session.flush()
        return _to_dto(row)

    async def mark_documents_indexed(self, document_ids: Sequence[UUID]) -> None:
        """Mark processed documents as INDEXED."""
        if not document_ids:
            return
        stmt = (
            update(Document)
            .where(Document.id.in_(list(document_ids)))
            .values(ingest_status=IngestStatus.INDEXED)
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def get_ready_collection(
        self,
        *,
        collection_name: str | None = None,
        dense_model: str | None = None,
        require_sparse: bool = False,
    ) -> IndexCollectionDTO | None:
        """Return a READY collection matching name or dense_model (latest first)."""
        stmt = select(IndexCollection).where(IndexCollection.status == CollectionStatus.READY)
        if collection_name is not None:
            stmt = stmt.where(IndexCollection.name == collection_name)
        else:
            if dense_model is not None:
                stmt = stmt.where(IndexCollection.dense_model == dense_model)
            if require_sparse:
                stmt = stmt.where(IndexCollection.sparse_model.is_not(None))
        stmt = stmt.order_by(IndexCollection.built_at.desc()).limit(1)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_dto(row) if row is not None else None
