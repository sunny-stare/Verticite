"""Deterministic citation precision and coverage metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.schemas.agent import CitationTraceDTO


def citation_precision(citations: Sequence[CitationTraceDTO]) -> float | None:
    """Fraction of emitted citations that passed validation (`None` if none emitted)."""
    if not citations:
        return None
    valid_count = sum(1 for c in citations if c.validated)
    return valid_count / len(citations)


def citation_coverage(
    *,
    total_claims: int,
    cited_claims: int,
) -> float | None:
    """Fraction of answer claims backed by at least one valid citation."""
    if total_claims <= 0:
        return None
    return min(1.0, max(0.0, cited_claims / total_claims))
