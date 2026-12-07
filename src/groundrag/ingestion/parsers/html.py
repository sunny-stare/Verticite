"""HTML parser using trafilatura and BeautifulSoup preserving heading structure."""

from __future__ import annotations

from pathlib import PurePosixPath

import trafilatura
from bs4 import BeautifulSoup

from groundrag.errors import DomainValidationError
from groundrag.ingestion.cleaning import normalize_text, sha256_text
from groundrag.ingestion.metadata import optional_str, parse_optional_date
from groundrag.schemas.ingestion import DocType, ParsedDocument, SectionSpan

_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCK_TAGS = frozenset({"p", "li", "pre", "blockquote", "dt", "dd", "tr"})
_NOISE_TAGS = ("script", "style", "noscript", "nav", "footer", "aside")


def _extract_html_meta(soup: BeautifulSoup, source_uri: str) -> dict[str, object]:
    meta: dict[str, object] = {}
    if soup.html and isinstance(soup.html.get("lang"), str):
        meta["language"] = soup.html["lang"]
    if soup.title and soup.title.string:
        meta["title"] = normalize_text(soup.title.string)
    for tag in soup.find_all("meta"):
        name = tag.get("name") or tag.get("property")
        content = tag.get("content")
        if isinstance(name, str) and isinstance(content, str):
            key = name.strip().lower()
            if key in {"author", "date", "article:published_time", "dc.date"}:
                meta[key] = content.strip()
    meta.setdefault("title", PurePosixPath(source_uri).stem)
    return meta


def _collect_blocks(soup: BeautifulSoup) -> list[tuple[tuple[str, ...], str]]:
    for noise in soup.find_all(list(_NOISE_TAGS)):
        noise.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    stack: list[tuple[int, str]] = []
    blocks: list[tuple[tuple[str, ...], str]] = []

    for elem in root.find_all(list(_HEADING_TAGS | _BLOCK_TAGS)):
        if elem.name in _HEADING_TAGS:
            heading = normalize_text(elem.get_text(" ", strip=True))
            if not heading:
                continue
            level = int(elem.name[1:])
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            blocks.append((tuple(item[1] for item in stack), heading))
        elif elem.find(list(_HEADING_TAGS)) is None:
            text = normalize_text(elem.get_text(" ", strip=True))
            if text:
                blocks.append((tuple(item[1] for item in stack), text))
    return blocks


def _assemble_text_and_sections(
    blocks: list[tuple[tuple[str, ...], str]],
) -> tuple[str, tuple[SectionSpan, ...]]:
    parts: list[str] = []
    sections: list[SectionSpan] = []
    cursor = 0
    current_path: tuple[str, ...] | None = None
    section_start = 0

    for path, block_text in blocks:
        if parts:
            cursor += 2
        start = cursor
        parts.append(block_text)
        cursor += len(block_text)
        if current_path is None:
            current_path = path
            section_start = start
        elif path != current_path:
            sections.append(
                SectionSpan(char_start=section_start, char_end=start - 2, section_path=current_path)
            )
            current_path = path
            section_start = start

    full_text = "\n\n".join(parts)
    if current_path is not None and full_text:
        sections.append(
            SectionSpan(
                char_start=section_start,
                char_end=len(full_text),
                section_path=current_path,
            )
        )
    return full_text, tuple(sections)


def parse_html(
    raw_bytes: bytes,
    *,
    source_uri: str,
    default_version_label: str | None = None,
) -> ParsedDocument:
    """Parse raw HTML bytes into a normalized ParsedDocument preserving headings."""
    try:
        raw_html = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_html = raw_bytes.decode("latin-1")

    full_soup = BeautifulSoup(raw_html, "html.parser")
    meta = _extract_html_meta(full_soup, source_uri)

    extracted_html = trafilatura.extract(
        raw_html,
        output_format="html",
        include_comments=False,
        include_tables=True,
    )
    content_soup = BeautifulSoup(extracted_html, "html.parser") if extracted_html else full_soup
    blocks = _collect_blocks(content_soup)
    if not blocks and extracted_html:
        blocks = _collect_blocks(full_soup)

    text, sections = _assemble_text_and_sections(blocks)
    if not text:
        raise DomainValidationError(f"HTML document contains no extractable text: {source_uri}")

    first_h1 = next((path[0] for path, _ in blocks if path), None)
    title = optional_str(meta.get("title")) or first_h1 or PurePosixPath(source_uri).stem
    published = parse_optional_date(
        meta.get("article:published_time") or meta.get("date") or meta.get("dc.date")
    )

    return ParsedDocument(
        source_uri=source_uri,
        title=title,
        doc_type=DocType.HTML,
        text=text,
        content_hash=sha256_text(text),
        language=(optional_str(meta.get("language")) or "en").split("-", maxsplit=1)[0],
        author=optional_str(meta.get("author")),
        published_at=published,
        version_label=default_version_label,
        sections=sections,
        pages=(),
        metadata=meta,
    )
