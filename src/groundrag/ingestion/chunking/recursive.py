"""Recursive boundary-aware token chunker."""

from __future__ import annotations

from typing import TYPE_CHECKING

from groundrag.ingestion.chunking.base import slice_token_span, tokenize_spans

if TYPE_CHECKING:
    from groundrag.schemas.ingestion import ChunkDraft, ChunkingConfigDTO, ParsedDocument


class RecursiveChunker:
    """Splits full document text at paragraph, line, sentence, or token boundaries."""

    def chunk(self, doc: ParsedDocument, cfg: ChunkingConfigDTO) -> list[ChunkDraft]:
        """Chunk `doc.text` while respecting exact char offsets."""
        tokens = tokenize_spans(doc.text)
        if not tokens:
            return []
        default_path = doc.sections[0].section_path if len(doc.sections) == 1 else ()
        return slice_token_span(
            doc.text,
            tokens,
            cfg,
            section_path=default_path,
            pages=doc.pages,
            start_chunk_index=0,
        )
