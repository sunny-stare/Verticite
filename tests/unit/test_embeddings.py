"""Unit tests for embedder slugs, collection naming, and SentenceTransformerEmbedder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from groundrag.embeddings import st_embedder
from groundrag.embeddings.base import collection_name_for, embedder_slug
from groundrag.embeddings.st_embedder import SentenceTransformerEmbedder

if TYPE_CHECKING:
    import pytest


def test_embedder_slug_and_collection_name() -> None:
    assert embedder_slug("BAAI/bge-small-en-v1.5") == "baai_bge_small_en_v1_5"
    name = collection_name_for("abcdef1234567890", "BAAI/bge-small-en-v1.5")
    assert name == "chunks__abcdef12__baai_bge_small_en_v1_5"
    long_slug = embedder_slug("sentence-transformers/all-MiniLM-L6-v2")
    assert len(long_slug) <= 28
    assert long_slug != embedder_slug("sentence-transformers/all-MiniLM-L12-v2")


def test_sentence_transformer_embedder_lazy_loads_and_encodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[str] = []

    class _FakeModel:
        def __init__(self, model_name: str) -> None:
            created.append(model_name)

        def get_embedding_dimension(self) -> int:
            return 4

        def encode(
            self,
            sentences: list[str],
            *,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
            assert normalize_embeddings is True
            assert show_progress_bar is False
            return np.array([[0.5, 0.5, 0.5, 0.5] for _ in sentences], dtype=np.float32)

    monkeypatch.setattr(st_embedder, "SentenceTransformer", _FakeModel)

    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", dim=384)
    assert created == []
    assert embedder.embed_documents([]) == []
    assert created == []

    vecs = embedder.embed_documents(["hello"])
    assert created == ["BAAI/bge-small-en-v1.5"]
    assert embedder.dim == 4
    assert len(vecs) == 1
    assert len(vecs[0]) == 4
    assert embedder.embed_query("query") == vecs[0]
