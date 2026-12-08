"""Deterministic citation validator enforcing `ARCHITECTURE.md` §6.1 invariants."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from groundrag.schemas.agent import Citation, DraftCitation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.schemas.retrieval import RetrievedChunk

_MARKER_RE = re.compile(r"\[(\d+)\]")


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace to single spaces and strip ends."""
    return " ".join(text.split())


class CitationCheckRecord(BaseModel):
    """Per-citation validation record persisted to the `citations` table."""

    model_config = ConfigDict(frozen=True)

    chunk_id_str: str
    ordinal: int
    quote: str
    claim_text: str
    validated: bool
    validation_method: str = "whitespace_substring_and_marker"


class CitationValidationResult(BaseModel):
    """Outcome of deterministic citation validation."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    reason: str | None = None
    validated_citations: tuple[Citation, ...] = ()
    records: tuple[CitationCheckRecord, ...] = ()


def validate_citations(
    *,
    answer_text: str,
    draft_citations: Sequence[DraftCitation],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> CitationValidationResult:
    """Validate that every `[n]` marker maps to a citation whose quote is in the chunk."""
    if not answer_text.strip():
        return CitationValidationResult(valid=False, reason="Answer text is empty.")
    if not draft_citations:
        return CitationValidationResult(valid=False, reason="No citations provided.")

    chunk_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    markers = [c.marker for c in draft_citations]
    if len(markers) != len(set(markers)):
        return CitationValidationResult(valid=False, reason="Duplicate citation markers.")

    referenced = {int(m) for m in _MARKER_RE.findall(answer_text)}
    marker_set = set(markers)
    if referenced != marker_set:
        return CitationValidationResult(
            valid=False,
            reason=(
                f"Answer markers {sorted(referenced)} do not match "
                f"citation markers {sorted(marker_set)}."
            ),
        )

    validated: list[Citation] = []
    records: list[CitationCheckRecord] = []
    failure_reasons: list[str] = []

    for ordinal, draft in enumerate(draft_citations, start=1):
        chunk = chunk_by_id.get(draft.chunk_id)
        if chunk is None:
            records.append(
                CitationCheckRecord(
                    chunk_id_str=str(draft.chunk_id),
                    ordinal=ordinal,
                    quote=draft.quote,
                    claim_text=draft.claim_text,
                    validated=False,
                )
            )
            failure_reasons.append(f"Marker [{draft.marker}] references unknown chunk_id.")
            continue

        norm_quote = normalize_whitespace(draft.quote)
        norm_chunk = normalize_whitespace(chunk.text)
        is_valid = bool(norm_quote) and norm_quote in norm_chunk
        records.append(
            CitationCheckRecord(
                chunk_id_str=str(draft.chunk_id),
                ordinal=ordinal,
                quote=draft.quote,
                claim_text=draft.claim_text,
                validated=is_valid,
            )
        )
        if not is_valid:
            failure_reasons.append(
                f"Marker [{draft.marker}] quote is not a substring of chunk {chunk.chunk_id}."
            )
            continue

        validated.append(
            Citation(
                marker=draft.marker,
                chunk_id=chunk.chunk_id,
                document_title=chunk.document_title,
                source_uri=chunk.source_uri,
                section_path=chunk.section_path,
                page=chunk.page_start,
                quote=draft.quote,
                claim_text=draft.claim_text,
            )
        )

    if failure_reasons:
        return CitationValidationResult(
            valid=False,
            reason="; ".join(failure_reasons),
            validated_citations=(),
            records=tuple(records),
        )

    return CitationValidationResult(
        valid=True,
        validated_citations=tuple(validated),
        records=tuple(records),
    )
