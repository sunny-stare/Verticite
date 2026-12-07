"""Single-document parse + chunk pipeline executed off the asyncio event loop."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from groundrag.ingestion.chunking import build_chunker
from groundrag.ingestion.cleaning import sha256_text
from groundrag.ingestion.parsers import parse_html, parse_markdown, parse_pdf
from groundrag.schemas.ingestion import (
    ChunkDraft,
    ChunkingConfigDTO,
    DocType,
    ParsedDocument,
)

if TYPE_CHECKING:
    from groundrag.ingestion.discover import DiscoveredFile


def compute_chunking_config_hash(cfg: ChunkingConfigDTO) -> str:
    """Compute a deterministic SHA-256 hash for a chunking configuration."""
    canonical = json.dumps(
        cfg.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_text(canonical)


def parse_discovered_file(
    discovered: DiscoveredFile,
    default_version_label: str | None = None,
) -> ParsedDocument:
    """Read and parse a single raw corpus file into a ParsedDocument."""
    raw_bytes = discovered.path.read_bytes()
    if discovered.doc_type == DocType.MARKDOWN:
        return parse_markdown(
            raw_bytes,
            source_uri=discovered.source_uri,
            default_version_label=default_version_label,
        )
    if discovered.doc_type == DocType.HTML:
        return parse_html(
            raw_bytes,
            source_uri=discovered.source_uri,
            default_version_label=default_version_label,
        )
    return parse_pdf(
        raw_bytes,
        source_uri=discovered.source_uri,
        default_version_label=default_version_label,
    )


def chunk_parsed_document(doc: ParsedDocument, cfg: ChunkingConfigDTO) -> list[ChunkDraft]:
    """Chunk a ParsedDocument using the configured chunking strategy."""
    chunker = build_chunker(cfg.strategy)
    return chunker.chunk(doc, cfg)
