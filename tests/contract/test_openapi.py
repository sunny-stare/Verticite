"""OpenAPI contract tests for v1 endpoints and schemas."""

from __future__ import annotations

from groundrag.api.app import create_app
from groundrag.config import Environment, Settings


def test_openapi_schema_exposes_v1_routes() -> None:
    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    schema = app.openapi()

    assert schema["info"]["title"] == "GroundRAG API"
    paths = schema["paths"]
    assert "/api/v1/health/live" in paths
    assert "/api/v1/health/ready" in paths
    assert "/api/v1/ingest" in paths
    assert "/api/v1/ingest/{job_id}" in paths
    assert "/api/v1/documents" in paths
    assert "/api/v1/documents/{document_id}" in paths
    assert "/api/v1/chunks/{chunk_id}" in paths
    assert "/api/v1/retrieve" in paths
    assert "/api/v1/query" in paths
    assert "/api/v1/runs/{run_id}" in paths
    assert "/api/v1/runs/{run_id}/trace" in paths
    assert "/api/v1/approvals/{tool_call_id}" in paths
    assert "/api/v1/evals/runs" in paths
    assert "/api/v1/evals/runs/{run_id}" in paths
    assert "post" in paths["/api/v1/ingest"]
    assert "post" in paths["/api/v1/retrieve"]
    assert "post" in paths["/api/v1/query"]
    assert "post" in paths["/api/v1/approvals/{tool_call_id}"]
    assert "post" in paths["/api/v1/evals/runs"]
    assert "get" in paths["/api/v1/chunks/{chunk_id}"]
    assert "get" in paths["/api/v1/runs/{run_id}"]
    assert "get" in paths["/api/v1/runs/{run_id}/trace"]
    assert "get" in paths["/api/v1/evals/runs/{run_id}"]
