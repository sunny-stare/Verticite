"""FastEmbed sparse vector embedder adapter (BM25 / SPLADE)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Protocol, cast

from groundrag.embeddings.base import SparseVector

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastembed import SparseTextEmbedding


class _SparseEmbeddingFactory(Protocol):
    def __call__(self, *, model_name: str) -> SparseTextEmbedding: ...


class FastEmbedSparseEmbedder:
    """Sparse embedder backed by `fastembed.SparseTextEmbedding` (lazy loaded)."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self._model_name = model_name
        self._model: SparseTextEmbedding | None = None

    @property
    def name(self) -> str:
        """Model identifier."""
        return self._model_name

    def _get_model(self) -> SparseTextEmbedding:
        if self._model is None:
            mod = importlib.import_module("fastembed")
            cls = cast("_SparseEmbeddingFactory", mod.SparseTextEmbedding)
            self._model = cls(model_name=self._model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Embed a batch of passages into sparse term-weight vectors."""
        if not texts:
            return []
        model = self._get_model()
        embeddings = model.embed(list(texts))
        return [
            SparseVector(
                indices=tuple(int(i) for i in emb.indices.tolist()),
                values=tuple(float(v) for v in emb.values.tolist()),
            )
            for emb in embeddings
        ]

    def embed_query(self, text: str) -> SparseVector:
        """Embed a single query into a sparse vector."""
        model = self._get_model()
        emb = next(iter(model.query_embed(text)))
        return SparseVector(
            indices=tuple(int(i) for i in emb.indices.tolist()),
            values=tuple(float(v) for v in emb.values.tolist()),
        )
