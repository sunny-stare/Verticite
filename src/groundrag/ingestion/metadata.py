"""Metadata extraction helpers for Markdown frontmatter and document dates."""

from __future__ import annotations

import re
from datetime import date, datetime

import yaml

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_PDF_DATE_MIN_LEN = 10


def to_json_safe(value: object) -> object:
    """Recursively convert YAML/metadata values into JSON-serializable primitives."""
    if isinstance(value, date | datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_json_safe(item) for item in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def extract_frontmatter(raw_markdown: str) -> tuple[dict[str, object], str]:
    """Extract optional YAML frontmatter from Markdown, returning (meta, body)."""
    normalized = raw_markdown.replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONTMATTER_RE.match(normalized)
    if match is None:
        return {}, normalized
    try:
        loaded = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, normalized
    if not isinstance(loaded, dict):
        return {}, normalized
    meta: dict[str, object] = {str(k): to_json_safe(v) for k, v in loaded.items()}
    return meta, normalized[match.end() :]


def parse_optional_date(raw: object) -> date | None:
    """Parse an ISO-8601 date or PDF date string into a date if valid."""
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        return raw.date()
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if (
        cleaned.startswith("D:")
        and len(cleaned) >= _PDF_DATE_MIN_LEN
        and cleaned[2:_PDF_DATE_MIN_LEN].isdigit()
    ):
        cleaned = f"{cleaned[2:6]}-{cleaned[6:8]}-{cleaned[8:10]}"
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        return None


def optional_str(raw: object) -> str | None:
    """Return a non-empty stripped string or None."""
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    return stripped or None
