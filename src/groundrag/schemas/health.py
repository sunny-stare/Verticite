"""Health endpoint response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class LiveResponse(BaseModel):
    """Response for liveness probe."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"


class ReadinessChecks(BaseModel):
    """Per-dependency readiness statuses."""

    model_config = ConfigDict(frozen=True)

    postgres: Literal["ok"] = "ok"
    qdrant: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    """Response for readiness probe."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    checks: ReadinessChecks
