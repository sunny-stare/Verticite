"""Embedder protocols and deterministic FakeEmbedder for unit/smoke tests."""

from __future__ import annotations

import hashlib
import math
import re
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def embedder_slug(model_name: str) -> str:
    """Convert an embedder model name into a safe Qdrant collection slug."""
    cleaned = _SLUG_RE.sub("_", model_name.lower()).strip("_")
    return cleaned[:48] or "embedder"


def collection_name_for(chunk_config_hash: str, embedder_name: str) -> str:
    """Build deterministic collection name `chunks__{chunk_hash8}__{embedder_slug}`."""
    return f"chunks__{chunk_config_hash[:8]}__{embedder_slug(embedder_name)}"


class Embedder(Protocol):
    """Dense text embedder contract."""

    @property
    def name(self) -> str:
        """Model identifier."""
        ...

    @property
    def dim(self) -> int:
        """Embedding vector dimensionality."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user query."""
        ...


class FakeEmbedder:
    """Deterministic hash-based unit-vector embedder (no model download)."""

    def __init__(self, *, name: str = "fake-embedder", dim: int = 384) -> None:
        if dim <= 0:
            msg = "dim must be positive"
            raise ValueError(msg)
        self.name = name
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts deterministically."""
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed query text deterministically."""
        return self._embed_one(text)

    def _embed_one(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self.dim:
            digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            for idx in range(0, len(digest), 4):
                if len(values) >= self.dim:
                    break
                raw = int.from_bytes(digest[idx : idx + 4], "big", signed=False)
                values.append((raw / 2**31) - 1.0)
            counter += 1
        norm = math.sqrt(sum(v * v for v in values))
        if norm == 0.0:
            return [1.0 if i == 0 else 0.0 for i in range(self.dim)]
        return [v / norm for v in values]
