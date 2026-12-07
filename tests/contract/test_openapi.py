"""OpenAPI contract tests for M1 health endpoints and error schemas."""

from __future__ import annotations

from groundrag.api.app import create_app
from groundrag.config import Environment, Settings


def test_openapi_schema_exposes_v1_health_routes() -> None:
    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    schema = app.openapi()

    assert schema["info"]["title"] == "GroundRAG API"
    paths = schema["paths"]
    assert "/api/v1/health/live" in paths
    assert "/api/v1/health/ready" in paths
    assert "get" in paths["/api/v1/health/live"]
    assert "get" in paths["/api/v1/health/ready"]
