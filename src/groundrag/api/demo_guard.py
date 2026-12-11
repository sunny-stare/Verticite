"""Public demo protections: read-only guard, per-IP rate limiter, and canned fallback."""

import time
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Annotated
from uuid import UUID, uuid4

from fastapi import Depends, Request

from groundrag.api.deps import get_settings
from groundrag.config import Settings
from groundrag.errors import ForbiddenError, RateLimitError
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunStatus,
    AnswerPayload,
    Citation,
    UsageInfo,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def require_writable(settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """Reject mutating operations when `DEMO_READ_ONLY=true`."""
    if settings.demo_read_only:
        raise ForbiddenError(
            "Mutations are disabled because DEMO_READ_ONLY is enabled.",
            code="demo_read_only",
        )


def client_ip_from_request(request: Request) -> str:
    """Resolve client IP from `X-Forwarded-For` (first entry) or socket client."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",", maxsplit=1)[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window rate limiter."""

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: float = 60.0,
        clock: "Callable[[], float]" = time.monotonic,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        """Record a hit for `key` or raise `RateLimitError` if limit is exceeded."""
        if self._max_requests <= 0:
            return
        now = self._clock()
        cutoff = now - self._window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._max_requests:
            raise RateLimitError(
                f"Rate limit exceeded ({self._max_requests} requests per "
                f"{int(self._window_seconds)}s).",
                code="rate_limit_exceeded",
            )
        bucket.append(now)


def get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    """Return the per-IP rate limiter from `app.state`."""
    limiter = getattr(request.app.state, "rate_limiter", None)
    if isinstance(limiter, SlidingWindowRateLimiter):
        return limiter
    return SlidingWindowRateLimiter(max_requests=0)


def _normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split()).rstrip("?!.")


_CANNED_EXAMPLES: dict[str, AnswerPayload] = {
    "when does postgresql choose a bitmap scan over an index scan": AnswerPayload(
        run_id=UUID("00000000-0000-4000-8000-000000000101"),
        status=AgentRunStatus.ANSWERED,
        answer=(
            "PostgreSQL uses a bitmap index scan when the number of matching rows is large "
            "enough that a plain index scan would incur excessive random heap I/O, but small "
            "enough that a sequential scan is still slower; it can also combine multiple "
            "indexes via bitmap AND/OR operations [1]."
        ),
        citations=(
            Citation(
                marker=1,
                chunk_id=UUID("00000000-0000-4000-8000-000000000201"),
                document_title="11.5. Combining Multiple Indexes",
                source_uri="https://www.postgresql.org/docs/16/indexes-bitmap-scans.html",
                section_path=("Chapter 11. Indexes", "11.5. Combining Multiple Indexes"),
                quote=(
                    "A bitmap index scan is intermediate between a plain index scan and a "
                    "sequential scan."
                ),
            ),
        ),
        usage=UsageInfo(latency_ms=0, input_tokens=0, output_tokens=0, cost_usd=0.0),
    ),
    "how do i configure redis cluster sharding": AnswerPayload(
        run_id=UUID("00000000-0000-4000-8000-000000000102"),
        status=AgentRunStatus.ABSTAINED,
        answer=(
            "I cannot answer this from the loaded PostgreSQL 16 documentation corpus because "
            "it is outside the scope of the corpus."
        ),
        abstain_reason=AbstainReason.OUT_OF_SCOPE,
        usage=UsageInfo(latency_ms=0, input_tokens=0, output_tokens=0, cost_usd=0.0),
    ),
}


def match_canned_example(query: str) -> AnswerPayload | None:
    """Return a pre-recorded `AnswerPayload` if `query` matches a canned demo example."""
    matched = _CANNED_EXAMPLES.get(_normalize_query(query))
    if matched is None:
        return None
    return matched.model_copy(update={"run_id": uuid4()})
