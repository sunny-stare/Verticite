"""Observability tracer protocol and no-op default implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from groundrag.schemas.agent import AgentRunTraceResponse


class RunTracer(Protocol):
    """Optional external trace exporter contract (DB tracing remains authoritative)."""

    async def export_run(self, trace: AgentRunTraceResponse) -> None:
        """Export a completed agent run trace without failing the request path."""
        ...


class NoopTracer:
    """Default tracer when `TRACING_BACKEND=db`."""

    async def export_run(self, trace: AgentRunTraceResponse) -> None:
        """No-op export; DB trace tables already store the authoritative trace."""
        _ = trace
