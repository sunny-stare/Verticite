"""Allow-listed Qdrant metadata filter construction and section prefix helpers."""

from __future__ import annotations

from datetime import UTC, datetime, time
from typing import TYPE_CHECKING

from qdrant_client import models

if TYPE_CHECKING:
    from groundrag.schemas.retrieval import RetrievalFilters


def build_section_prefixes(section_path: tuple[str, ...]) -> list[str]:
    """Generate hierarchical prefix keys for exact prefix matching in Qdrant."""
    if not section_path:
        return []
    prefixes: list[str] = []
    for idx in range(1, len(section_path) + 1):
        prefix = section_path[:idx]
        prefixes.append(" > ".join(prefix))
        slash = "/".join(prefix)
        if slash not in prefixes:
            prefixes.append(slash)
    return prefixes


def build_qdrant_filter(filters: RetrievalFilters) -> models.Filter | None:
    """Convert allow-listed `RetrievalFilters` into a Qdrant `Filter`."""
    conditions: list[models.Condition] = []

    if filters.corpus:
        conditions.append(
            models.FieldCondition(
                key="corpus",
                match=models.MatchAny(any=list(filters.corpus)),
            )
        )
    if filters.doc_type:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchAny(any=[dt.value for dt in filters.doc_type]),
            )
        )
    if filters.version_label:
        conditions.append(
            models.FieldCondition(
                key="version_label",
                match=models.MatchAny(any=list(filters.version_label)),
            )
        )
    if filters.section_path:
        cleaned = filters.section_path.strip()
        if cleaned:
            conditions.append(
                models.FieldCondition(
                    key="section_prefixes",
                    match=models.MatchValue(value=cleaned),
                )
            )
    if filters.published_at and (
        filters.published_at.gte is not None or filters.published_at.lte is not None
    ):
        gte_dt = (
            datetime.combine(filters.published_at.gte, time.min, tzinfo=UTC)
            if filters.published_at.gte is not None
            else None
        )
        lte_dt = (
            datetime.combine(filters.published_at.lte, time.max, tzinfo=UTC)
            if filters.published_at.lte is not None
            else None
        )
        conditions.append(
            models.FieldCondition(
                key="published_at",
                range=models.DatetimeRange(gte=gte_dt, lte=lte_dt),
            )
        )

    if not conditions:
        return None
    return models.Filter(must=conditions)
