"""Pure retrieval evaluation metrics, span-overlap relevance, and bootstrap CIs."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from groundrag.schemas.eval import BootstrapCI

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.schemas.eval import GoldEvidenceSpan


def chunk_matches_span(
    *,
    chunk_source_uri: str,
    chunk_start: int,
    chunk_end: int,
    span: GoldEvidenceSpan,
    threshold: float = 0.5,
) -> bool:
    """Return True iff chunk overlaps `span` by >= `threshold` of span or chunk length."""
    if chunk_source_uri != span.doc_source_uri:
        return False
    if chunk_end <= chunk_start or span.char_end <= span.char_start:
        return False
    overlap = max(0, min(chunk_end, span.char_end) - max(chunk_start, span.char_start))
    if overlap == 0:
        return False
    span_len = span.char_end - span.char_start
    chunk_len = chunk_end - chunk_start
    return (overlap / span_len) >= threshold or (overlap / chunk_len) >= threshold


def compute_retrieval_hits(
    chunk_spans: Sequence[tuple[str, int, int]],
    gold_evidence: Sequence[GoldEvidenceSpan],
    *,
    threshold: float = 0.5,
) -> list[bool]:
    """Return per-rank boolean relevance for each retrieved chunk."""
    if not gold_evidence:
        return [False for _ in chunk_spans]
    return [
        any(
            chunk_matches_span(
                chunk_source_uri=uri,
                chunk_start=start,
                chunk_end=end,
                span=span,
                threshold=threshold,
            )
            for span in gold_evidence
        )
        for uri, start, end in chunk_spans
    ]


def compute_deduplicated_hits(
    chunk_spans: Sequence[tuple[str, int, int]],
    gold_evidence: Sequence[GoldEvidenceSpan],
    *,
    threshold: float = 0.5,
) -> list[bool]:
    """Return binary per-rank gains crediting each gold span at most once (first match)."""
    if not gold_evidence:
        return [False for _ in chunk_spans]
    covered: set[int] = set()
    gains: list[bool] = []
    for uri, start, end in chunk_spans:
        newly_covered = [
            idx
            for idx, span in enumerate(gold_evidence)
            if idx not in covered
            and chunk_matches_span(
                chunk_source_uri=uri,
                chunk_start=start,
                chunk_end=end,
                span=span,
                threshold=threshold,
            )
        ]
        if newly_covered:
            covered.update(newly_covered)
            gains.append(True)
        else:
            gains.append(False)
    return gains


def recall_at_k_spans(
    chunk_spans: Sequence[tuple[str, int, int]],
    gold_evidence: Sequence[GoldEvidenceSpan],
    k: int,
    *,
    threshold: float = 0.5,
) -> float:
    """Fraction of distinct gold spans covered by at least one chunk in top-`k`."""
    if not gold_evidence or k <= 0:
        return 0.0
    top_chunks = chunk_spans[:k]
    matched = sum(
        1
        for span in gold_evidence
        if any(
            chunk_matches_span(
                chunk_source_uri=uri,
                chunk_start=start,
                chunk_end=end,
                span=span,
                threshold=threshold,
            )
            for uri, start, end in top_chunks
        )
    )
    return matched / len(gold_evidence)


def hit_rate_at_k(hits: Sequence[bool], k: int) -> float:
    """Return 1.0 if at least one relevant chunk appears in top-`k`, else 0.0."""
    if k <= 0 or not hits:
        return 0.0
    return 1.0 if any(hits[:k]) else 0.0


def reciprocal_rank(hits: Sequence[bool]) -> float:
    """Return 1 / 1-based rank of first relevant chunk, or 0.0 if none."""
    for idx, is_hit in enumerate(hits):
        if is_hit:
            return 1.0 / (idx + 1)
    return 0.0


def ndcg_at_k(hits: Sequence[bool], total_relevant: int, k: int) -> float:
    """Compute binary-relevance nDCG@k normalized by ideal DCG@k."""
    if total_relevant <= 0 or k <= 0 or not hits:
        return 0.0
    dcg = sum((1.0 / math.log2(idx + 2)) for idx, hit in enumerate(hits[:k]) if hit)
    ideal_count = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_count))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 500,
    seed: int = 42,
) -> BootstrapCI:
    """Compute deterministic percentile 95% bootstrap confidence interval."""
    if not values:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0)
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return BootstrapCI(mean=mean_val, ci_low=mean_val, ci_high=mean_val)

    rng = random.Random(seed)  # noqa: S311  # deterministic statistical bootstrap
    sample_means: list[float] = []
    for _ in range(n_resamples):
        resample = [values[rng.randrange(n)] for _ in range(n)]
        sample_means.append(sum(resample) / n)
    sample_means.sort()
    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    return BootstrapCI(
        mean=mean_val,
        ci_low=sample_means[low_idx],
        ci_high=sample_means[high_idx],
    )


def percentile(values: Sequence[float], pct: float) -> float:
    """Return linear-interpolated percentile `pct` in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)
