"""Corpus manifest loading and raw document file discovery."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from typing import TYPE_CHECKING

import yaml
from pydantic import ValidationError

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.ingestion.cleaning import sha256_bytes
from groundrag.schemas.ingestion import CorpusManifest, DocType

if TYPE_CHECKING:
    from pathlib import Path

_EXTENSION_MAP: dict[str, DocType] = {
    ".md": DocType.MARKDOWN,
    ".markdown": DocType.MARKDOWN,
    ".html": DocType.HTML,
    ".htm": DocType.HTML,
    ".pdf": DocType.PDF,
}


@dataclass(frozen=True)
class DiscoveredFile:
    """A raw corpus file selected for ingestion."""

    path: Path
    source_uri: str
    doc_type: DocType


def load_corpus_manifest(corpus_dir: Path) -> tuple[CorpusManifest, str]:
    """Load and validate `corpus.yaml` and return `(manifest, manifest_sha256)`."""
    manifest_path = corpus_dir / "corpus.yaml"
    if not manifest_path.is_file():
        raise NotFoundError(f"Corpus manifest not found: {manifest_path}")
    raw_bytes = manifest_path.read_bytes()
    try:
        parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise DomainValidationError(f"Invalid corpus.yaml syntax: {manifest_path}") from exc
    if not isinstance(parsed, dict):
        raise DomainValidationError("corpus.yaml must be a YAML mapping")
    try:
        manifest = CorpusManifest.model_validate(parsed)
    except ValidationError as exc:
        raise DomainValidationError(f"Invalid corpus.yaml schema: {manifest_path}") from exc
    return manifest, sha256_bytes(raw_bytes)


def _matches_any(rel_posix: str, patterns: tuple[str, ...]) -> bool:
    name = rel_posix.rsplit("/", maxsplit=1)[-1]
    return any(fnmatch(rel_posix, pat) or fnmatch(name, pat) for pat in patterns)


def discover_corpus_files(corpus_dir: Path, manifest: CorpusManifest) -> list[DiscoveredFile]:
    """Discover supported raw files under `corpus_dir/raw` matching manifest rules."""
    raw_dir = corpus_dir / "raw"
    if not raw_dir.is_dir():
        raise NotFoundError(f"Corpus raw directory not found: {raw_dir}")

    discovered: list[DiscoveredFile] = []
    for file_path in sorted(raw_dir.rglob("*")):
        if not file_path.is_file():
            continue
        doc_type = _EXTENSION_MAP.get(file_path.suffix.lower())
        if doc_type is None:
            continue
        rel_posix = file_path.relative_to(raw_dir).as_posix()
        if manifest.exclude and _matches_any(rel_posix, manifest.exclude):
            continue
        if manifest.include and not _matches_any(rel_posix, manifest.include):
            continue
        source_uri = f"corpus://{manifest.name}/{rel_posix}"
        discovered.append(DiscoveredFile(path=file_path, source_uri=source_uri, doc_type=doc_type))
    return discovered
