"""Unit tests for cleaning, metadata, discovery, and Markdown/HTML/PDF parsers."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.ingestion.cleaning import normalize_text, sha256_text
from groundrag.ingestion.discover import discover_corpus_files, load_corpus_manifest
from groundrag.ingestion.metadata import extract_frontmatter, parse_optional_date
from groundrag.ingestion.parsers import parse_html, parse_markdown, parse_pdf
from groundrag.schemas.ingestion import DocType

FIXTURE_CORPUS = Path("tests/fixtures/docs/pg_sample")


def test_normalize_text_and_sha256() -> None:
    raw = "  hello  \r\n\r\n\r\nworld \t \r"
    cleaned = normalize_text(raw)
    assert cleaned == "hello\n\nworld"
    assert sha256_text(cleaned) == sha256_text("hello\n\nworld")


def test_metadata_frontmatter_and_pdf_date() -> None:
    meta, body = extract_frontmatter("---\ntitle: Demo\n---\n# Heading\nBody")
    assert meta["title"] == "Demo"
    assert body.startswith("# Heading")

    bad_meta, bad_body = extract_frontmatter("---\n: [\n---\nBody")
    assert bad_meta == {}
    assert "Body" in bad_body

    assert parse_optional_date("D:20260310120000Z") == date(2026, 3, 10)
    assert parse_optional_date("2026-01-15") == date(2026, 1, 15)
    assert parse_optional_date("not-a-date") is None


def test_discover_corpus_files_and_manifest_validation(tmp_path: Path) -> None:
    manifest, manifest_hash = load_corpus_manifest(FIXTURE_CORPUS)
    assert manifest.name == "pg_sample"
    assert len(manifest_hash) == 64

    files = discover_corpus_files(FIXTURE_CORPUS, manifest)
    uris = [f.source_uri for f in files]
    assert uris == [
        "corpus://pg_sample/corrupt.pdf",
        "corpus://pg_sample/indexes.md",
        "corpus://pg_sample/mvcc.html",
        "corpus://pg_sample/planner.pdf",
    ]

    with pytest.raises(NotFoundError):
        load_corpus_manifest(tmp_path / "missing")

    bad_dir = tmp_path / "bad_corpus"
    bad_dir.mkdir()
    (bad_dir / "corpus.yaml").write_text("name: ''\n", encoding="utf-8")
    with pytest.raises(DomainValidationError):
        load_corpus_manifest(bad_dir)

    missing_raw = tmp_path / "no_raw"
    missing_raw.mkdir()
    (missing_raw / "corpus.yaml").write_text("name: no_raw\nlicense: MIT\n", encoding="utf-8")
    m2, _ = load_corpus_manifest(missing_raw)
    with pytest.raises(NotFoundError):
        discover_corpus_files(missing_raw, m2)

    filtered = tmp_path / "filtered"
    (filtered / "raw/ignored").mkdir(parents=True)
    (filtered / "raw/ignored/skip.md").write_text("# Skip", encoding="utf-8")
    (filtered / "raw/notes.txt").write_text("ignored ext", encoding="utf-8")
    (filtered / "raw/keep.md").write_text("# Keep", encoding="utf-8")
    (filtered / "corpus.yaml").write_text(
        "name: filtered\nlicense: MIT\ninclude:\n  - '*.md'\nexclude:\n  - 'ignored/*'\n",
        encoding="utf-8",
    )
    m3, _ = load_corpus_manifest(filtered)
    kept = discover_corpus_files(filtered, m3)
    assert [f.source_uri for f in kept] == ["corpus://filtered/keep.md"]


def test_parse_markdown_extracts_headings_and_frontmatter() -> None:
    raw = (FIXTURE_CORPUS / "raw/indexes.md").read_bytes()
    doc = parse_markdown(
        raw,
        source_uri="corpus://pg_sample/indexes.md",
        default_version_label="16",
    )
    assert doc.doc_type == DocType.MARKDOWN
    assert doc.title == "Index Types in PostgreSQL"
    assert doc.author == "PostgreSQL Docs Team"
    assert doc.published_at == date(2026, 1, 15)
    assert doc.version_label == "16"
    assert any(s.section_path == ("Chapter 11. Indexes", "11.2 Index Types") for s in doc.sections)
    for sec in doc.sections:
        assert doc.text[sec.char_start : sec.char_end]


def test_parse_markdown_rejects_empty_and_bad_utf8() -> None:
    with pytest.raises(DomainValidationError):
        parse_markdown(b"\xff\xfe", source_uri="corpus://bad.md")
    with pytest.raises(DomainValidationError):
        parse_markdown(b"   \n  ", source_uri="corpus://empty.md")


def test_parse_html_preserves_headings_and_metadata() -> None:
    raw = (FIXTURE_CORPUS / "raw/mvcc.html").read_bytes()
    doc = parse_html(raw, source_uri="corpus://pg_sample/mvcc.html", default_version_label="16")
    assert doc.doc_type == DocType.HTML
    assert doc.title == "Concurrency Control and MVCC"
    assert doc.author == "PG Documentation"
    assert doc.published_at == date(2026, 2, 1)
    assert "Multiversion Concurrency Control" in doc.text
    assert any("13.2 Transaction Isolation" in s.section_path for s in doc.sections)

    with pytest.raises(DomainValidationError):
        parse_html(b"<html><body></body></html>", source_uri="corpus://empty.html")


def test_parse_pdf_tracks_pages_and_rejects_corrupt() -> None:
    raw = (FIXTURE_CORPUS / "raw/planner.pdf").read_bytes()
    doc = parse_pdf(raw, source_uri="corpus://pg_sample/planner.pdf", default_version_label="16")
    assert doc.doc_type == DocType.PDF
    assert doc.title == "Performance Tips and EXPLAIN"
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert len(doc.sections) == 2
    assert doc.sections[1].section_path == ("Using EXPLAIN", "Planner Statistics")

    corrupt = (FIXTURE_CORPUS / "raw/corrupt.pdf").read_bytes()
    with pytest.raises(DomainValidationError, match="Corrupt"):
        parse_pdf(corrupt, source_uri="corpus://pg_sample/corrupt.pdf")

    with pytest.raises(DomainValidationError, match="Corrupt"):
        parse_pdf(b"", source_uri="corpus://pg_sample/empty.pdf")
