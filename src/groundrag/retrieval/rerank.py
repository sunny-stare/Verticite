"""Reranker contract, deterministic FakeReranker, and CrossEncoder implementation."""

from __future__ import annotations

import importlib
import re
from typing import TYPE_CHECKING, Protocol, cast

from groundrag.schemas.retrieval import RetrievalStage, RetrievedChunk

if TYPE_CHECKING:
    from collections.abc import Sequence


class _CrossEncoderModel(Protocol):
    def predict(self, sentences: list[tuple[str, str]]) -> Sequence[float]: ...


class _CrossEncoderFactory(Protocol):
    def __call__(
        self,
        model_name_or_path: str,
        *,
        local_files_only: bool = False,
    ) -> _CrossEncoderModel: ...


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Reranker(Protocol):
    """Cross-encoder or heuristic reranker contract."""

    @property
    def name(self) -> str:
        """Reranker identifier."""
        ...

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score candidate chunks against `query` and return the top `top_k`."""
        ...


def finalize_reranked(
    chunks: Sequence[RetrievedChunk],
    scores: Sequence[float],
    *,
    top_k: int,
) -> list[RetrievedChunk]:
    """Order `chunks` by descending reranker `scores` and truncate to `top_k`."""
    if top_k <= 0 or not chunks:
        return []
    if len(chunks) != len(scores):
        msg = "chunks and scores lengths must match"
        raise ValueError(msg)
    ranked = sorted(
        zip(scores, range(len(chunks)), chunks, strict=True),
        key=lambda item: (-float(item[0]), item[1]),
    )[:top_k]
    return [
        chunk.model_copy(
            update={
                "score": float(score),
                "rank": idx,
                "stage": RetrievalStage.RERANKED,
            }
        )
        for idx, (score, _, chunk) in enumerate(ranked, start=1)
    ]


class FakeReranker:
    """Deterministic lexical-overlap reranker for offline tests and smoke evals."""

    def __init__(self, *, name: str = "fake-reranker") -> None:
        self._name = name

    @property
    def name(self) -> str:
        """Reranker identifier."""
        return self._name

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score candidates by query token Jaccard overlap + tiny original-score tiebreak."""
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        scores: list[float] = []
        for chunk in chunks:
            c_tokens = set(_TOKEN_RE.findall(chunk.text.lower()))
            overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
            scores.append(overlap + 1e-4 * float(chunk.score))
        return finalize_reranked(chunks, scores, top_k=top_k)


class CrossEncoderReranker:
    """Lazy-loaded `sentence_transformers.CrossEncoder` reranker."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        local_files_only: bool = False,
    ) -> None:
        self._model_name = model_name
        self._local_files_only = local_files_only
        self._model: _CrossEncoderModel | None = None

    @property
    def name(self) -> str:
        """Reranker identifier."""
        return self._model_name

    def _get_model(self) -> _CrossEncoderModel:
        if self._model is None:
            mod = importlib.import_module("sentence_transformers")
            cls = cast("_CrossEncoderFactory", mod.CrossEncoder)
            self._model = cls(
                self._model_name,
                local_files_only=self._local_files_only,
            )
        return self._model

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score `(query, chunk.text)` pairs with the cross-encoder and truncate to `top_k`."""
        if top_k <= 0 or not chunks:
            return []
        model = self._get_model()
        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = model.predict(pairs)
        scores = [float(val) for val in raw_scores]
        return finalize_reranked(chunks, scores, top_k=top_k)
