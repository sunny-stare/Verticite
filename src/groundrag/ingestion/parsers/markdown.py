"""Markdown parser using markdown-it-py to extract heading-mapped spans."""

from __future__ import annotations

from pathlib import PurePosixPath

from markdown_it import MarkdownIt

from groundrag.errors import DomainValidationError
from groundrag.ingestion.cleaning import normalize_text, sha256_text
from groundrag.ingestion.metadata import extract_frontmatter, optional_str, parse_optional_date
from groundrag.schemas.ingestion import DocType, ParsedDocument, SectionSpan

_MD = MarkdownIt("commonmark")


def _line_start_offsets(text: str) -> list[int]:
    offsets = [0]
    for line in text.split("\n")[:-1]:
        offsets.append(offsets[-1] + len(line) + 1)
    return offsets


def _extract_heading_events(text: str) -> list[tuple[int, int, str]]:
    tokens = _MD.parse(text)
    events: list[tuple[int, int, str]] = []
    for idx, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.map is not None and idx + 1 < len(tokens):
            level = int(tok.tag[1:])
            heading_text = normalize_text(tokens[idx + 1].content)
            if heading_text:
                events.append((tok.map[0], level, heading_text))
    return events


def _build_sections(text: str, events: list[tuple[int, int, str]]) -> tuple[SectionSpan, ...]:
    if not text:
        return ()
    if not events:
        return (SectionSpan(char_start=0, char_end=len(text), section_path=()),)

    line_offsets = _line_start_offsets(text)
    sections: list[SectionSpan] = []
    stack: list[tuple[int, str]] = []

    first_char = line_offsets[events[0][0]]
    if first_char > 0:
        sections.append(SectionSpan(char_start=0, char_end=first_char, section_path=()))

    for idx, (line_no, level, heading) in enumerate(events):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        start = line_offsets[line_no]
        end = line_offsets[events[idx + 1][0]] if idx + 1 < len(events) else len(text)
        if end > start:
            sections.append(
                SectionSpan(
                    char_start=start,
                    char_end=end,
                    section_path=tuple(item[1] for item in stack),
                )
            )
    return tuple(sections)


def parse_markdown(
    raw_bytes: bytes,
    *,
    source_uri: str,
    default_version_label: str | None = None,
) -> ParsedDocument:
    """Parse raw Markdown bytes into a normalized ParsedDocument with section spans."""
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DomainValidationError(f"Markdown file is not valid UTF-8: {source_uri}") from exc

    frontmatter, body = extract_frontmatter(raw_text)
    normalized = normalize_text(body)
    if not normalized:
        raise DomainValidationError(f"Markdown document is empty: {source_uri}")

    events = _extract_heading_events(normalized)
    sections = _build_sections(normalized, events)
    fallback_title = PurePosixPath(source_uri).stem
    first_heading = events[0][2] if events else None
    title = optional_str(frontmatter.get("title")) or first_heading or fallback_title

    return ParsedDocument(
        source_uri=source_uri,
        title=title,
        doc_type=DocType.MARKDOWN,
        text=normalized,
        content_hash=sha256_text(normalized),
        language=optional_str(frontmatter.get("language")) or "en",
        author=optional_str(frontmatter.get("author")),
        published_at=parse_optional_date(frontmatter.get("published_at")),
        version_label=optional_str(frontmatter.get("version_label")) or default_version_label,
        sections=sections,
        pages=(),
        metadata=frontmatter,
    )
