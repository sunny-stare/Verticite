"""Unit tests for M2 ingestion, document, and chunk HTTP endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from groundrag.api.app import create_app
from groundrag.api.deps import (
    IngestionTaskContext,
    get_ingestion_service,
    get_ingestion_task_context,
)
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.api.v1 import ingest as ingest_route
from groundrag.config import Environment, Settings
from groundrag.schemas.ingestion import (
    CorpusManifest,
    IngestAcceptedResponse,
    IngestRequest,
)
from groundrag.services.ingestion_service import IngestionService
from tests.fakes import InMemoryIngestionRepository

if TYPE_CHECKING:
    import pytest

FIXTURES_ROOT = Path("tests/fixtures/docs")


class _DummySession:
    async def commit(self) -> None:
        return None


def test_ingest_and_browse_endpoints_via_api(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = InMemoryIngestionRepository()
    service = IngestionService(repo, corpora_root=FIXTURES_ROOT)
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        corpora_dir=str(FIXTURES_ROOT),
    )
    app = create_app(settings)

    async def _override_service() -> IngestionService:
        return service

    async def _direct_bg(
        *,
        session_factory: object,
        corpora_root: Path,
        job_id: UUID,
        corpus_id: UUID,
        manifest: CorpusManifest,
        request: IngestRequest,
        embedder: object = None,
        sparse_embedder: object = None,
        vector_store: object = None,
    ) -> None:
        del session_factory, corpora_root, embedder, sparse_embedder, vector_store
        await service.run_job(job_id, corpus_id, manifest, request)

    monkeypatch.setattr(ingest_route, "_run_background_ingestion", _direct_bg)

    async def _override_ctx() -> IngestionTaskContext:
        return IngestionTaskContext(
            service=service,
            session=_DummySession(),  # type: ignore[arg-type]  # lightweight async commit stub
            session_factory=object(),  # type: ignore[arg-type]  # bypassed by _direct_bg
            corpora_root=FIXTURES_ROOT,
        )

    app.dependency_overrides[get_ingestion_service] = _override_service
    app.dependency_overrides[get_ingestion_task_context] = _override_ctx

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/ingest",
            json={
                "corpus": "pg_sample",
                "chunking": {
                    "strategy": "heading_aware",
                    "chunk_size_tokens": 60,
                    "overlap_tokens": 10,
                },
            },
        )
        assert resp.status_code == 202
        accepted = IngestAcceptedResponse.model_validate(resp.json())

        job_resp = client.get(f"/api/v1/ingest/{accepted.job_id}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        assert job_data["status"] == "completed"
        assert job_data["counts"]["docs_ingested"] == 3
        assert job_data["counts"]["failures"] == 1

        docs_resp = client.get("/api/v1/documents?limit=2")
        assert docs_resp.status_code == 200
        docs_page1 = docs_resp.json()
        assert len(docs_page1["items"]) == 2
        assert docs_page1["next_cursor"] is not None

        docs_resp2 = client.get(f"/api/v1/documents?limit=2&cursor={docs_page1['next_cursor']}")
        assert docs_resp2.status_code == 200
        assert len(docs_resp2.json()["items"]) == 1

        first_doc_id = docs_page1["items"][0]["id"]
        doc_detail = client.get(f"/api/v1/documents/{first_doc_id}")
        assert doc_detail.status_code == 200
        assert doc_detail.json()["chunk_count"] >= 1

        chunk_id = next(iter(repo.chunks.keys()))
        chunk_resp = client.get(f"/api/v1/chunks/{chunk_id}")
        assert chunk_resp.status_code == 200
        assert chunk_resp.json()["source_uri"].startswith("corpus://pg_sample/")

        missing = client.get(f"/api/v1/chunks/{uuid4()}")
        assert missing.status_code == 404
        assert missing.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
