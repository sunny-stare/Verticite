"""PDF parser using PyMuPDF tracking 1-indexed page spans and optional TOC sections."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import cast

import pymupdf

from groundrag.errors import DomainValidationError
from groundrag.ingestion.cleaning import normalize_text, sha256_text
from groundrag.ingestion.metadata import optional_str, parse_optional_date, to_json_safe
from groundrag.schemas.ingestion import DocType, PageSpan, ParsedDocument, SectionSpan

_TOC_MIN_FIELDS = 3


def _extract_pages(doc: pymupdf.Document) -> tuple[str, tuple[PageSpan, ...]]:
    parts: list[str] = []
    pages: list[PageSpan] = []
    cursor = 0

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        raw_page_text = str(page.get_text("text"))  # type: ignore[no-untyped-call]  # pymupdf method lacks typing
        cleaned = normalize_text(raw_page_text)
        if not cleaned:
            continue
        if parts:
            cursor += 2
        start = cursor
        parts.append(cleaned)
        cursor += len(cleaned)
        pages.append(PageSpan(char_start=start, char_end=cursor, page_number=page_idx + 1))

    return "\n\n".join(parts), tuple(pages)


def _toc_to_sections(
    toc_entries: list[list[object]],
    pages: tuple[PageSpan, ...],
    text_len: int,
) -> tuple[SectionSpan, ...]:
    if not toc_entries or not pages:
        return ()

    page_start_map = {span.page_number: span.char_start for span in pages}
    events: list[tuple[int, int, str]] = []
    for entry in toc_entries:
        if len(entry) < _TOC_MIN_FIELDS:
            continue
        level_obj, title_obj, page_obj = entry[0], entry[1], entry[2]
        if isinstance(level_obj, int) and isinstance(title_obj, str) and isinstance(page_obj, int):
            char_pos = page_start_map.get(page_obj)
            title_clean = normalize_text(title_obj)
            if char_pos is not None and title_clean:
                events.append((char_pos, level_obj, title_clean))

    if not events:
        return ()

    sections: list[SectionSpan] = []
    stack: list[tuple[int, str]] = []
    for idx, (start, level, title) in enumerate(events):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = events[idx + 1][0] if idx + 1 < len(events) else text_len
        if end > start:
            sections.append(
                SectionSpan(
                    char_start=start,
                    char_end=end,
                    section_path=tuple(item[1] for item in stack),
                )
            )
    return tuple(sections)


def parse_pdf(
    raw_bytes: bytes,
    *,
    source_uri: str,
    default_version_label: str | None = None,
) -> ParsedDocument:
    """Parse PDF bytes into a normalized ParsedDocument with page and TOC spans."""
    if not raw_bytes:
        raise DomainValidationError(f"Corrupt or empty PDF: {source_uri}", code="corrupt_pdf")
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")  # type: ignore[no-untyped-call]  # pymupdf Document.__init__ untyped
    except Exception as exc:
        raise DomainValidationError(
            f"Corrupt or unreadable PDF: {source_uri}",
            code="corrupt_pdf",
        ) from exc

    try:
        if len(doc) == 0:
            raise DomainValidationError(f"PDF has zero pages: {source_uri}", code="corrupt_pdf")
        text, pages = _extract_pages(doc)
        if not text:
            raise DomainValidationError(
                f"PDF contains no extractable text: {source_uri}",
                code="empty_pdf",
            )
        raw_meta = cast("dict[str, object]", doc.metadata or {})
        toc_entries = cast("list[list[object]]", doc.get_toc(simple=True))
        sections = _toc_to_sections(toc_entries, pages, len(text))
    finally:
        doc.close()  # type: ignore[no-untyped-call]  # pymupdf Document.close untyped

    title = optional_str(raw_meta.get("title")) or PurePosixPath(source_uri).stem
    return ParsedDocument(
        source_uri=source_uri,
        title=title,
        doc_type=DocType.PDF,
        text=text,
        content_hash=sha256_text(text),
        language="en",
        author=optional_str(raw_meta.get("author")),
        published_at=parse_optional_date(raw_meta.get("creationDate")),
        version_label=default_version_label,
        sections=sections,
        pages=pages,
        metadata={k: to_json_safe(v) for k, v in raw_meta.items() if v is not None},
    )
