"""Exact (SHA-256) and near-duplicate (MinHash LSH) chunk deduplication."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from datasketch import (  # type: ignore[import-untyped]  # datasketch lacks py.typed stubs
    MinHash,
    MinHashLSH,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

_WORD_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class DedupeCandidate:
    """Minimal chunk view needed for exact and MinHash deduplication."""

    chunk_id: UUID
    text: str
    text_hash: str


def _build_shingles(text: str, k: int = 3) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _build_minhash(shingles: set[str], num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for shingle in sorted(shingles):
        mh.update(shingle.encode("utf-8"))
    return mh


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_chunk_duplicates(
    candidates: Sequence[DedupeCandidate],
    *,
    jaccard_threshold: float = 0.85,
    num_perm: int = 128,
) -> dict[UUID, UUID]:
    """Return `{duplicate_chunk_id: canonical_chunk_id}` for exact and near-duplicates."""
    exact_seen: dict[str, UUID] = {}
    canonical_shingles: dict[UUID, set[str]] = {}
    lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
    duplicates: dict[UUID, UUID] = {}

    for item in candidates:
        canonical_exact = exact_seen.get(item.text_hash)
        if canonical_exact is not None:
            if canonical_exact != item.chunk_id:
                duplicates[item.chunk_id] = canonical_exact
            continue

        shingles = _build_shingles(item.text)
        mh = _build_minhash(shingles, num_perm)
        matched_id: UUID | None = None
        for key in lsh.query(mh):
            other_id = next(
                (cid for cid in canonical_shingles if str(cid) == str(key)),
                None,
            )
            if (
                other_id is not None
                and other_id != item.chunk_id
                and _jaccard(shingles, canonical_shingles[other_id]) >= jaccard_threshold
            ):
                matched_id = other_id
                break

        if matched_id is not None:
            duplicates[item.chunk_id] = matched_id
            continue

        exact_seen[item.text_hash] = item.chunk_id
        canonical_shingles[item.chunk_id] = shingles
        lsh.insert(str(item.chunk_id), mh)

    return duplicates
