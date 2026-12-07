"""Unit and Hypothesis property tests for chunkers and offset invariants."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from groundrag.ingestion.chunking import HeadingAwareChunker, RecursiveChunker, build_chunker
from groundrag.ingestion.cleaning import sha256_text
from groundrag.schemas.ingestion import (
    ChunkingConfigDTO,
    ChunkingStrategy,
    DocType,
    PageSpan,
    ParsedDocument,
    SectionSpan,
)


def _sample_doc(text: str, *, sections: tuple[SectionSpan, ...] = ()) -> ParsedDocument:
    return ParsedDocument(
        source_uri="corpus://test/doc.md",
        title="Doc",
        doc_type=DocType.MARKDOWN,
        text=text,
        content_hash=sha256_text(text),
        sections=sections,
    )


def test_chunking_config_rejects_overlap_gte_chunk_size() -> None:
    with pytest.raises(ValidationError):
        ChunkingConfigDTO(chunk_size_tokens=50, overlap_tokens=50)
    with pytest.raises(ValidationError):
        ChunkingConfigDTO(chunk_size_tokens=50, overlap_tokens=60)


def test_heading_aware_chunker_preserves_sections_and_pages() -> None:
    p1 = "Alpha section explains B-tree indexes. " * 12
    p2 = "Beta section explains Bitmap index scans. " * 12
    text = f"{p1.strip()}\n\n{p2.strip()}"
    split_pos = text.index("\n\n") + 2
    doc = ParsedDocument(
        source_uri="corpus://test/doc.pdf",
        title="Doc",
        doc_type=DocType.PDF,
        text=text,
        content_hash=sha256_text(text),
        sections=(
            SectionSpan(char_start=0, char_end=split_pos - 2, section_path=("Chapter 1",)),
            SectionSpan(
                char_start=split_pos,
                char_end=len(text),
                section_path=("Chapter 1", "Section 2"),
            ),
        ),
        pages=(
            PageSpan(char_start=0, char_end=split_pos - 2, page_number=1),
            PageSpan(char_start=split_pos, char_end=len(text), page_number=2),
        ),
    )

    cfg = ChunkingConfigDTO(
        strategy=ChunkingStrategy.HEADING_AWARE,
        chunk_size_tokens=30,
        overlap_tokens=5,
    )
    chunks = build_chunker(cfg.strategy).chunk(doc, cfg)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text
        assert 1 <= chunk.token_count <= cfg.chunk_size_tokens
    assert chunks[0].section_path == ("Chapter 1",)
    assert chunks[0].page_start == 1
    assert chunks[-1].section_path == ("Chapter 1", "Section 2")
    assert chunks[-1].page_end == 2


def test_empty_text_produces_zero_chunks() -> None:
    doc = _sample_doc("   \n  ")
    cfg = ChunkingConfigDTO(
        strategy=ChunkingStrategy.RECURSIVE,
        chunk_size_tokens=20,
        overlap_tokens=0,
    )
    assert RecursiveChunker().chunk(doc, cfg) == []
    assert HeadingAwareChunker().chunk(doc, cfg) == []


@settings(max_examples=75)
@given(
    words=st.lists(
        st.text(
            alphabet=st.characters(min_codepoint=97, max_codepoint=122),
            min_size=1,
            max_size=10,
        ),
        min_size=1,
        max_size=180,
    ),
    separators=st.lists(
        st.sampled_from([" ", " ", " ", ". ", "\n", "\n\n"]),
        min_size=1,
        max_size=180,
    ),
    chunk_size=st.integers(min_value=20, max_value=60),
    overlap_ratio=st.floats(min_value=0.0, max_value=0.45),
    strategy=st.sampled_from([ChunkingStrategy.RECURSIVE, ChunkingStrategy.HEADING_AWARE]),
)
def test_chunk_offsets_round_trip_and_respect_bounds(
    words: list[str],
    separators: list[str],
    chunk_size: int,
    overlap_ratio: float,
    strategy: ChunkingStrategy,
) -> None:
    parts: list[str] = []
    for idx, word in enumerate(words):
        if idx > 0:
            parts.append(separators[idx % len(separators)])
        parts.append(word)
    text = "".join(parts)

    mid = len(text) // 2
    sections = (
        (
            SectionSpan(char_start=0, char_end=mid, section_path=("S1",)),
            SectionSpan(char_start=mid, char_end=len(text), section_path=("S2",)),
        )
        if mid > 0
        else (SectionSpan(char_start=0, char_end=len(text), section_path=("S1",)),)
    )
    doc = _sample_doc(text, sections=sections)
    overlap = int(chunk_size * overlap_ratio)
    cfg = ChunkingConfigDTO(
        strategy=strategy,
        chunk_size_tokens=chunk_size,
        overlap_tokens=overlap,
    )

    chunks = build_chunker(strategy).chunk(doc, cfg)
    assert len(chunks) >= 1
    for expected_idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == expected_idx
        assert doc.text[chunk.char_start : chunk.char_end] == chunk.text
        assert 1 <= chunk.token_count <= chunk_size
