"""Manual live smoke test: 5 real questions answered with citations from `/chunks/{id}`."""

from __future__ import annotations

import httpx
import pytest

from groundrag.api.app import create_app
from groundrag.config import Settings

_LIVE_QUESTIONS = [
    "What index types does PostgreSQL 16 support?",
    "When does PostgreSQL choose a bitmap scan over an index scan?",
    "What is MVCC in PostgreSQL?",
    "How does VACUUM work in PostgreSQL?",
    "What is a partial index in PostgreSQL?",
]


@pytest.mark.live
async def test_live_five_questions_with_chunk_rendering() -> None:
    """Manual smoke test against configured Postgres, Qdrant, and real LLM."""
    settings = Settings()
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for question in _LIVE_QUESTIONS:
                resp = await client.post("/api/v1/query", json={"query": question}, timeout=60.0)
                assert resp.status_code == 200
                payload = resp.json()
                assert payload["status"] == "answered"
                assert len(payload["citations"]) >= 1
                for cit in payload["citations"]:
                    chunk_resp = await client.get(f"/api/v1/chunks/{cit['chunk_id']}")
                    assert chunk_resp.status_code == 200
                    chunk_text = " ".join(chunk_resp.json()["text"].split())
                    assert " ".join(cit["quote"].split()) in chunk_text
