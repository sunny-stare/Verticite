"""Local SentenceTransformer dense embedder adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray


class _EmbeddingModel(Protocol):
    def get_sentence_embedding_dimension(self) -> int | None: ...

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> NDArray[np.float32]: ...


class SentenceTransformerEmbedder:
    """Dense embedder backed by `sentence-transformers` with lazy model loading."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", *, dim: int = 384) -> None:
        self.name = model_name
        self._dim = dim
        self._model: _EmbeddingModel | None = None

    @property
    def dim(self) -> int:
        """Return embedding vector dimensionality."""
        if self._model is not None:
            detected = self._model.get_sentence_embedding_dimension()
            if detected is not None:
                return int(detected)
        return self._dim

    def _get_model(self) -> _EmbeddingModel:
        if self._model is None:
            loaded = SentenceTransformer(self.name)
            self._model = cast("_EmbeddingModel", loaded)
            detected = self._model.get_sentence_embedding_dimension()
            if detected is not None:
                self._dim = int(detected)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document texts into L2-normalized dense vectors."""
        if not texts:
            return []
        arr = self._get_model().encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(v) for v in row] for row in arr.tolist()]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into an L2-normalized dense vector."""
        vectors = self.embed_documents([text])
        return vectors[0]
