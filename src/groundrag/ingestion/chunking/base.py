"""Chunker protocol and invariant-preserving token span utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from groundrag.ingestion.cleaning import sha256_text
from groundrag.schemas.ingestion import (
    ChunkDraft,
    ChunkingConfigDTO,
    PageSpan,
    ParsedDocument,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class TokenSpan:
    """Exact character offsets of a whitespace-delimited token in document text."""

    start: int
    end: int


class Chunker(Protocol):
    """Document chunking contract."""

    def chunk(self, doc: ParsedDocument, cfg: ChunkingConfigDTO) -> list[ChunkDraft]:
        """Split `doc` into chunks whose char offsets slice `doc.text` exactly."""
        ...


def tokenize_spans(text: str) -> list[TokenSpan]:
    """Return exact character spans for all non-whitespace tokens in `text`."""
    return [TokenSpan(start=m.start(), end=m.end()) for m in _TOKEN_RE.finditer(text)]


def resolve_page_range(
    pages: Sequence[PageSpan],
    char_start: int,
    char_end: int,
) -> tuple[int | None, int | None]:
    """Return `(page_start, page_end)` overlapping `[char_start, char_end)`."""
    overlapping = [
        p.page_number for p in pages if p.char_end > char_start and p.char_start < char_end
    ]
    if not overlapping:
        return None, None
    return min(overlapping), max(overlapping)


def _find_split_end(
    doc_text: str,
    tokens: Sequence[TokenSpan],
    start_idx: int,
    max_end: int,
) -> int:
    min_split = start_idx + max(1, (max_end - start_idx) // 2)
    for gap_pattern in ("\n\n", "\n"):
        for idx in range(max_end - 1, min_split - 1, -1):
            gap = doc_text[tokens[idx - 1].end : tokens[idx].start]
            if gap_pattern in gap:
                return idx
    for idx in range(max_end - 1, min_split - 1, -1):
        prev_char = doc_text[tokens[idx - 1].end - 1]
        if prev_char in ".!?":
            return idx
    return max_end


def slice_token_span(
    doc_text: str,
    tokens: Sequence[TokenSpan],
    cfg: ChunkingConfigDTO,
    *,
    section_path: tuple[str, ...],
    pages: Sequence[PageSpan],
    start_chunk_index: int,
) -> list[ChunkDraft]:
    """Slice `tokens` into bounded, overlapping `ChunkDraft` objects."""
    if not tokens:
        return []

    drafts: list[ChunkDraft] = []
    cursor = 0
    chunk_idx = start_chunk_index
    total = len(tokens)

    while cursor < total:
        max_end = min(cursor + cfg.chunk_size_tokens, total)
        end = max_end if max_end == total else _find_split_end(doc_text, tokens, cursor, max_end)
        char_start = tokens[cursor].start
        char_end = tokens[end - 1].end
        chunk_text = doc_text[char_start:char_end]
        page_start, page_end = resolve_page_range(pages, char_start, char_end)

        drafts.append(
            ChunkDraft(
                chunk_index=chunk_idx,
                text=chunk_text,
                text_hash=sha256_text(chunk_text),
                token_count=end - cursor,
                section_path=section_path,
                page_start=page_start,
                page_end=page_end,
                char_start=char_start,
                char_end=char_end,
            )
        )
        chunk_idx += 1
        if end >= total:
            break
        cursor = max(cursor + 1, end - cfg.overlap_tokens)
    return drafts
