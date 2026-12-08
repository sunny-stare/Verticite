"""Text normalization and deterministic content hashing."""

from __future__ import annotations

import hashlib
import re

_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)


def normalize_text(raw: str) -> str:
    """Normalize line endings, trailing spaces, and excessive blank lines."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _TRAILING_SPACE.sub("", normalized)
    normalized = _MULTI_BLANK_LINES.sub("\n\n", normalized)
    return normalized.strip()


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()
