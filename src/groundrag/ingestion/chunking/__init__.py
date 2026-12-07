"""Chunking protocols and implementations."""

from __future__ import annotations

from groundrag.ingestion.chunking.base import Chunker
from groundrag.ingestion.chunking.heading_aware import HeadingAwareChunker
from groundrag.ingestion.chunking.recursive import RecursiveChunker
from groundrag.schemas.ingestion import ChunkingStrategy


def build_chunker(strategy: ChunkingStrategy) -> Chunker:
    """Instantiate the Chunker implementation matching `strategy`."""
    if strategy == ChunkingStrategy.RECURSIVE:
        return RecursiveChunker()
    return HeadingAwareChunker()


__all__ = ["Chunker", "HeadingAwareChunker", "RecursiveChunker", "build_chunker"]
