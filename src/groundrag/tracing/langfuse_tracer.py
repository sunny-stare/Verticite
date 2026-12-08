"""Optional Langfuse trace exporter behind `TRACING_BACKEND=langfuse`."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx

from groundrag.logging import get_logger

if TYPE_CHECKING:
    from pydantic import SecretStr

    from groundrag.schemas.agent import AgentRunTraceResponse

_log = get_logger(__name__)
_DEFAULT_LANGFUSE_URL = "https://cloud.langfuse.com"


class LangfuseTracer:
    """Best-effort async Langfuse `/api/public/ingestion` exporter."""

    def __init__(
        self,
        *,
        public_key: str,
        secret_key: SecretStr,
        base_url: str = _DEFAULT_LANGFUSE_URL,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._public_key = public_key.strip()
        self._secret_key = secret_key
        self._base_url = (base_url or _DEFAULT_LANGFUSE_URL).rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(base_url=self._base_url)
        self._timeout_s = timeout_s

    async def aclose(self) -> None:
        """Close the owned HTTP client."""
        if self._owns_client:
            await self._client.aclose()

    def _auth_header(self) -> str:
        raw = f"{self._public_key}:{self._secret_key.get_secret_value()}".encode()
        return f"Basic {base64.b64encode(raw).decode('ascii')}"

    async def export_run(self, trace: AgentRunTraceResponse) -> None:
        """Export run and step spans to Langfuse; logs warning on error without raising."""
        if not self._public_key or not self._secret_key.get_secret_value().strip():
            _log.warning("langfuse_export_skipped_missing_keys", run_id=str(trace.run.id))
            return

        run = trace.run
        batch: list[dict[str, object]] = [
            {
                "id": str(uuid4()),
                "type": "trace-create",
                "timestamp": run.created_at.isoformat(),
                "body": {
                    "id": str(run.id),
                    "name": f"groundrag:{run.query_class.value}",
                    "input": {"query": run.query},
                    "output": {
                        "status": run.status.value,
                        "answer": run.answer.answer,
                    },
                    "metadata": {
                        "model": run.model,
                        "latency_ms": run.latency_ms,
                        "cost_usd": run.cost_usd,
                        "git_sha": run.git_sha,
                    },
                },
            }
        ]
        for step in trace.steps:
            batch.append(
                {
                    "id": str(uuid4()),
                    "type": "span-create",
                    "timestamp": step.created_at.isoformat(),
                    "body": {
                        "id": f"{run.id}-step-{step.ordinal}",
                        "traceId": str(run.id),
                        "name": step.node,
                        "input": step.input,
                        "output": step.output,
                        "metadata": {"latency_ms": step.latency_ms, "error": step.error},
                    },
                }
            )

        try:
            resp = await self._client.post(
                "/api/public/ingestion",
                json={"batch": batch},
                headers={
                    "authorization": self._auth_header(),
                    "content-type": "application/json",
                },
                timeout=self._timeout_s,
            )
            if resp.status_code >= httpx.codes.BAD_REQUEST:
                _log.warning(
                    "langfuse_export_http_error",
                    run_id=str(run.id),
                    status_code=resp.status_code,
                )
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            _log.warning(
                "langfuse_export_failed",
                run_id=str(run.id),
                error_type=type(exc).__name__,
            )
