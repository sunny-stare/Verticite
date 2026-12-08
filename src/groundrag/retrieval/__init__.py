"""Retrieval protocols and dense vector search implementations."""

from groundrag.retrieval.base import (
    ChunkVectorPoint,
    Retriever,
    TimedRetrievalResult,
    VectorStore,
)
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.filters import build_qdrant_filter, build_section_prefixes
from groundrag.retrieval.qdrant_store import QdrantVectorStore

__all__ = [
    "ChunkVectorPoint",
    "DenseRetriever",
    "QdrantVectorStore",
    "Retriever",
    "TimedRetrievalResult",
    "VectorStore",
    "build_qdrant_filter",
    "build_section_prefixes",
]
