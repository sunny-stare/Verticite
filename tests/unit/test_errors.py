"""Unit tests for domain exceptions and RFC 9457 problem+json mapping."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from groundrag.api.errors import PROBLEM_MEDIA_TYPE, register_exception_handlers
from groundrag.errors import (
    ConfigError,
    ConflictError,
    DependencyUnavailableError,
    DomainValidationError,
    ExternalServiceError,
    GroundRAGError,
    NotFoundError,
    RateLimitError,
)


def _make_error_app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    class Body(BaseModel):
        count: int

    @app.get("/err/not-found")
    async def err_not_found() -> None:
        raise NotFoundError("Chunk missing")

    @app.get("/err/conflict")
    async def err_conflict() -> None:
        raise ConflictError("Duplicate corpus")

    @app.get("/err/validation")
    async def err_validation() -> None:
        raise DomainValidationError("Invalid filter key")

    @app.get("/err/rate-limit")
    async def err_rate_limit() -> None:
        raise RateLimitError("Daily budget exceeded")

    @app.get("/err/unavailable")
    async def err_unavailable() -> None:
        raise DependencyUnavailableError("qdrant")

    @app.get("/err/external")
    async def err_external() -> None:
        raise ExternalServiceError("Provider timeout")

    @app.get("/err/config")
    async def err_config() -> None:
        raise ConfigError("Missing model")

    @app.get("/err/base")
    async def err_base() -> None:
        raise GroundRAGError("Generic domain error")

    @app.get("/err/unhandled")
    async def err_unhandled() -> None:
        raise RuntimeError("sensitive internal secret traceback detail")

    @app.post("/err/body")
    async def err_body(body: Body) -> dict[str, int]:
        return {"count": body.count}

    @app.get("/err/http")
    async def err_http() -> None:
        raise HTTPException(status_code=403, detail="Forbidden resource")

    return app


@pytest.mark.parametrize(
    ("path", "expected_status", "expected_code"),
    [
        ("/err/not-found", 404, "not_found"),
        ("/err/conflict", 409, "conflict"),
        ("/err/validation", 422, "validation_error"),
        ("/err/rate-limit", 429, "rate_limit_exceeded"),
        ("/err/unavailable", 503, "dependency_unavailable"),
        ("/err/external", 502, "external_service_error"),
        ("/err/config", 500, "config_error"),
        ("/err/base", 500, "internal_error"),
    ],
)
def test_domain_errors_mapped_to_problem_json(
    path: str,
    expected_status: int,
    expected_code: str,
) -> None:
    client = TestClient(_make_error_app(), raise_server_exceptions=False)
    response = client.get(path)
    assert response.status_code == expected_status
    assert response.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    body = response.json()
    assert body["status"] == expected_status
    assert body["code"] == expected_code
    assert body["instance"] == path
    assert body["type"].startswith("https://groundrag.local/errors/")


def test_unhandled_exception_does_not_leak_details() -> None:
    client = TestClient(_make_error_app(), raise_server_exceptions=False)
    response = client.get("/err/unhandled")
    assert response.status_code == 500
    assert response.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    body = response.json()
    assert "sensitive internal secret" not in body["detail"]
    assert body["detail"] == "An unexpected internal error occurred."


def test_request_validation_error_returns_problem_json() -> None:
    client = TestClient(_make_error_app(), raise_server_exceptions=False)
    response = client.post("/err/body", json={"count": "not-an-int"})
    assert response.status_code == 422
    assert response.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    assert response.json()["code"] == "request_validation_error"


def test_http_exception_returns_problem_json() -> None:
    client = TestClient(_make_error_app(), raise_server_exceptions=False)
    response = client.get("/err/http")
    assert response.status_code == 403
    assert response.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    assert response.json()["code"] == "http_403"
    assert response.json()["detail"] == "Forbidden resource"
