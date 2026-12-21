"""Unit tests for API key authentication, scopes, and trusted-proxy rate-limit keys."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from groundrag.api.app import create_app
from groundrag.config import Environment, Settings
from groundrag.errors import ConfigError


def test_auth_required_without_keys_fails_closed() -> None:
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        auth_required=True,
        api_keys_json="",
    )
    with pytest.raises(ConfigError, match="API_KEYS_JSON"):
        create_app(settings)


def test_auth_rejects_missing_invalid_and_insufficient_scope() -> None:
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        auth_required=True,
        api_keys_json=(
            '{"key-query": {"name": "q-user", "scopes": ["query"]},'
            ' "key-admin": {"name": "ops", "scopes": ["admin"]}}'
        ),
    )
    client = TestClient(create_app(settings))

    # Health stays public
    assert client.get("/api/v1/health/live").status_code == 200

    # Missing key -> 401
    missing = client.post("/api/v1/ingest", json={"corpus": "pg_sample"})
    assert missing.status_code == 401
    assert missing.json()["code"] == "unauthorized"

    # Invalid key -> 401
    invalid = client.post(
        "/api/v1/ingest",
        json={"corpus": "pg_sample"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert invalid.status_code == 401

    # Query key lacks admin scope -> 403
    forbidden = client.post(
        "/api/v1/ingest",
        json={"corpus": "pg_sample"},
        headers={"Authorization": "Bearer key-query"},
    )
    assert forbidden.status_code == 403
    assert forbidden.json()["code"] == "insufficient_scope"
