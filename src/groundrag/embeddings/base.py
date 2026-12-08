"""Embedder protocols and deterministic FakeEmbedder for unit/smoke tests."""

from __future__ import annotations

import hashlib
import math
import re
import zlib
from collections import Counter
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence


_SLUG_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SPARSE_BUCKETS = 65536
_MAX_SLUG_LEN = 28


class SparseVector(BaseModel):
    """Sparse lexical/SPLADE vector representation compatible with Qdrant sparse storage."""

    model_config = ConfigDict(frozen=True)

    indices: tuple[int, ...]
    values: tuple[float, ...]


def embedder_slug(model_name: str) -> str:
    """Convert an embedder model name into a compact, collision-safe Qdrant collection slug."""
    cleaned = _SLUG_RE.sub("_", model_name.lower()).strip("_")
    if not cleaned:
        return "embedder"
    if len(cleaned) <= _MAX_SLUG_LEN:
        return cleaned
    digest = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:6]
    prefix = cleaned[: _MAX_SLUG_LEN - 7].rstrip("_") or "emb"
    return f"{prefix}_{digest}"


def collection_name_for(
    chunk_config_hash: str,
    embedder_name: str,
    sparse_name: str | None = None,
) -> str:
    """Build deterministic collection name scoped by chunking, dense model, and optional sparse."""
    base = f"chunks__{chunk_config_hash[:8]}__{embedder_slug(embedder_name)}"
    if sparse_name:
        return f"{base}__{embedder_slug(sparse_name)[:24]}"
    return base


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


class SparseEmbedder(Protocol):
    """Sparse lexical/SPLADE text embedder contract."""

    @property
    def name(self) -> str:
        """Model identifier."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Embed a batch of document passages into sparse vectors."""
        ...

    def embed_query(self, text: str) -> SparseVector:
        """Embed a single user query into a sparse vector."""
        ...


class FakeSparseEmbedder:
    """Deterministic hashed-bag-of-words sparse embedder for offline tests."""

    def __init__(self, *, name: str = "fake-sparse") -> None:
        self.name = name

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Embed passages into hashed term-frequency sparse vectors."""
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> SparseVector:
        """Embed query text into a hashed term-frequency sparse vector."""
        return self._embed_one(text)

    def _embed_one(self, text: str) -> SparseVector:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return SparseVector(indices=(), values=())
        counts: Counter[int] = Counter(
            zlib.crc32(tok.encode("utf-8")) % _SPARSE_BUCKETS for tok in tokens
        )
        items = sorted(counts.items(), key=lambda pair: pair[0])
        return SparseVector(
            indices=tuple(idx for idx, _ in items),
            values=tuple(1.0 + math.log(freq) for _, freq in items),
        )
