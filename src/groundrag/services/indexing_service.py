"""Vector indexing and Postgres-to-Qdrant rebuild service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import anyio

from groundrag.embeddings.base import Embedder, SparseEmbedder, collection_name_for
from groundrag.errors import NotFoundError
from groundrag.ingestion.pipeline import compute_chunking_config_hash
from groundrag.retrieval.base import ChunkVectorPoint, VectorStore
from groundrag.schemas.retrieval import CollectionStatus, IndexCollectionDTO

if TYPE_CHECKING:
    from collections.abc import Callable

    from groundrag.repositories.index_repo import IndexRepository
    from groundrag.schemas.ingestion import ChunkingConfigDTO


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


class IndexingService:
    """Embeds Postgres chunks and indexes/rebuilds Qdrant collections."""

    def __init__(
        self,
        repo: IndexRepository,
        embedder: Embedder,
        vector_store: VectorStore,
        *,
        sparse_embedder: SparseEmbedder | None = None,
        clock: Callable[[], datetime] = _utcnow,
        batch_size: int = 64,
    ) -> None:
        self._repo = repo
        self._embedder = embedder
        self._vector_store = vector_store
        self._sparse_embedder = sparse_embedder
        self._clock = clock
        self._batch_size = batch_size

    async def index_corpus(
        self,
        corpus_name: str | None,
        chunk_cfg: ChunkingConfigDTO,
        *,
        rebuild: bool = False,
    ) -> IndexCollectionDTO:
        """Embed non-duplicate Postgres chunks and upsert into Qdrant."""
        cfg_hash = compute_chunking_config_hash(chunk_cfg)
        cfg_id = await self._repo.get_chunking_config_id(cfg_hash)
        if cfg_id is None:
            raise NotFoundError("Chunking configuration has no ingested documents yet.")

        chunks = await self._repo.list_indexable_chunks(corpus_name, cfg_id)
        sparse_name = self._sparse_embedder.name if self._sparse_embedder is not None else None
        collection_name = collection_name_for(cfg_hash, self._embedder.name, sparse_name)

        await self._repo.upsert_index_collection(
            name=collection_name,
            chunking_config_id=cfg_id,
            dense_model=self._embedder.name,
            dense_dim=self._embedder.dim,
            sparse_model=sparse_name,
            chunk_count=0,
            status=CollectionStatus.BUILDING,
            built_at=self._clock(),
        )
        await self._vector_store.ensure_collection(
            collection_name,
            self._embedder.dim,
            sparse=self._sparse_embedder is not None,
            recreate=rebuild,
        )

        total_upserted = 0
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            texts = [c.text for c in batch]
            vectors = await anyio.to_thread.run_sync(
                self._embedder.embed_documents,
                texts,
            )
            sparse_vectors = (
                await anyio.to_thread.run_sync(
                    self._sparse_embedder.embed_documents,
                    texts,
                )
                if self._sparse_embedder is not None
                else [None] * len(batch)
            )
            points = [
                ChunkVectorPoint(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    vector=vec,
                    sparse_vector=sparse_vec,
                    corpus=c.corpus,
                    doc_type=c.doc_type,
                    title=c.title,
                    source_uri=c.source_uri,
                    text=c.text,
                    section_path=c.section_path,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    published_at=c.published_at,
                    version_label=c.version_label,
                )
                for c, vec, sparse_vec in zip(batch, vectors, sparse_vectors, strict=True)
            ]
            total_upserted += await self._vector_store.upsert_chunks(
                collection_name,
                points,
                batch_size=self._batch_size,
            )

        doc_ids = list({c.document_id for c in chunks})
        await self._repo.mark_documents_indexed(doc_ids)

        return await self._repo.upsert_index_collection(
            name=collection_name,
            chunking_config_id=cfg_id,
            dense_model=self._embedder.name,
            dense_dim=self._embedder.dim,
            sparse_model=sparse_name,
            chunk_count=total_upserted,
            status=CollectionStatus.READY,
            built_at=self._clock(),
        )
