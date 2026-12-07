"""Heading-aware chunker preserving section hierarchy per chunk."""

from __future__ import annotations

from typing import TYPE_CHECKING

from groundrag.ingestion.chunking.base import slice_token_span, tokenize_spans
from groundrag.ingestion.chunking.recursive import RecursiveChunker

if TYPE_CHECKING:
    from groundrag.schemas.ingestion import ChunkDraft, ChunkingConfigDTO, ParsedDocument


class HeadingAwareChunker:
    """Chunks within each heading section so provenance `section_path` stays exact."""

    def chunk(self, doc: ParsedDocument, cfg: ChunkingConfigDTO) -> list[ChunkDraft]:
        """Split `doc` per `SectionSpan`, falling back to `RecursiveChunker` if none."""
        if not doc.sections:
            return RecursiveChunker().chunk(doc, cfg)

        all_tokens = tokenize_spans(doc.text)
        if not all_tokens:
            return []

        drafts: list[ChunkDraft] = []
        for span in doc.sections:
            span_tokens = [
                tok for tok in all_tokens if span.char_start <= tok.start < span.char_end
            ]
            if not span_tokens:
                continue
            section_drafts = slice_token_span(
                doc.text,
                span_tokens,
                cfg,
                section_path=span.section_path,
                pages=doc.pages,
                start_chunk_index=len(drafts),
            )
            drafts.extend(section_drafts)
        return drafts
