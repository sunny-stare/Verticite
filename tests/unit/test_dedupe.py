"""Unit tests for exact SHA-256 and near-duplicate MinHash chunk deduplication."""

from __future__ import annotations

from uuid import uuid4

from groundrag.ingestion.cleaning import sha256_text
from groundrag.ingestion.dedupe import DedupeCandidate, find_chunk_duplicates


def test_dedupe_flags_exact_and_near_duplicates() -> None:
    base_text = (
        "PostgreSQL chooses a bitmap index scan when multiple indexes are combined or when "
        "query selectivity falls in an intermediate range between sequential table scans and "
        "standard B-tree index scans across large heap tables in production workloads."
    )
    near_text = (
        "PostgreSQL chooses a bitmap index scan when multiple indexes are combined or when "
        "query selectivity falls inside an intermediate range between sequential table scans and "
        "standard B-tree index scans across large heap tables in production workloads."
    )
    distinct_text = (
        "VACUUM reclaims storage occupied by dead tuples during MVCC updates and deletes."
    )

    c1 = DedupeCandidate(chunk_id=uuid4(), text=base_text, text_hash=sha256_text(base_text))
    c2_exact = DedupeCandidate(chunk_id=uuid4(), text=base_text, text_hash=sha256_text(base_text))
    c3_near = DedupeCandidate(chunk_id=uuid4(), text=near_text, text_hash=sha256_text(near_text))
    c4_other = DedupeCandidate(
        chunk_id=uuid4(),
        text=distinct_text,
        text_hash=sha256_text(distinct_text),
    )

    dups = find_chunk_duplicates([c1, c2_exact, c3_near, c4_other], jaccard_threshold=0.8)
    assert dups[c2_exact.chunk_id] == c1.chunk_id
    assert dups[c3_near.chunk_id] == c1.chunk_id
    assert c4_other.chunk_id not in dups
    assert c1.chunk_id not in dups


def test_dedupe_handles_short_and_empty_texts() -> None:
    c1 = DedupeCandidate(chunk_id=uuid4(), text="hi", text_hash=sha256_text("hi"))
    c2 = DedupeCandidate(chunk_id=uuid4(), text="   ", text_hash=sha256_text("   "))
    dups = find_chunk_duplicates([c1, c2])
    assert dups == {}
