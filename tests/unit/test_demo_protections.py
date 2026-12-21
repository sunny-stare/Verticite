"""Unit tests for demo protections (read-only, budget cap, rate limit, canned fallback)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from groundrag.api.app import create_app
from groundrag.api.demo_guard import SlidingWindowRateLimiter
from groundrag.api.deps import get_query_service
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder
from groundrag.errors import RateLimitError
from groundrag.llm.fake import FakeLLM
from groundrag.retrieval.dense import DenseRetriever
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunDetailResponse,
    AgentRunStatus,
    AnswerPayload,
    ClassifyOutput,
    QueryClass,
)
from groundrag.schemas.ingestion import ChunkingConfigDTO, IngestRequest
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.query_service import QueryService
from tests.fakes import (
    InMemoryAgentRepository,
    InMemoryIndexRepository,
    InMemoryIngestionRepository,
    InMemoryVectorStore,
)


def _build_query_app(
    *,
    demo_read_only: bool = False,
    query_daily_budget_usd: float = 2.0,
    query_rate_limit_per_minute: int = 30,
    query_max_length: int = 2000,
    query_max_top_k: int = 20,
    initial_spend: float = 0.0,
    trusted_proxy_cidrs: str = "",
) -> tuple[TestClient, InMemoryAgentRepository]:
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    agent_repo = InMemoryAgentRepository()
    embedder = FakeEmbedder()
    vector_store = InMemoryVectorStore()
    asyncio.run(
        IngestionService(ing_repo, corpora_root=Path("tests/fixtures/docs")).ingest_corpus(
            IngestRequest(corpus="pg_sample", chunking=ChunkingConfigDTO())
        )
    )
    asyncio.run(
        IndexingService(idx_repo, embedder, vector_store).index_corpus(
            "pg_sample", ChunkingConfigDTO()
        )
    )
    if initial_spend > 0.0:
        run_id = uuid4()
        agent_repo.runs[run_id] = AgentRunDetailResponse(
            id=run_id,
            conversation_id=None,
            query="prior query",
            query_class=QueryClass.OUT_OF_SCOPE,
            status=AgentRunStatus.ABSTAINED,
            answer=AnswerPayload(
                run_id=run_id,
                status=AgentRunStatus.ABSTAINED,
                answer="Out of scope.",
                abstain_reason=AbstainReason.OUT_OF_SCOPE,
            ),
            retrieval_config={},
            agent_policy={},
            model="fake",
            prompt_versions={},
            latency_ms=1,
            input_tokens=0,
            output_tokens=0,
            cost_usd=initial_spend,
            trace_id=None,
            error=None,
            git_sha="deadbee",
            created_at=datetime.now(tz=UTC),
        )

    llm = FakeLLM(
        responder=lambda _s, _u, schema: (
            ClassifyOutput(query_class=QueryClass.OUT_OF_SCOPE)
            if schema is ClassifyOutput
            else schema.model_validate({})
        )
    )
    query_svc = QueryService(
        agent_repo=agent_repo,
        index_repo=idx_repo,
        llm=llm,
        dense_retriever=DenseRetriever(embedder, vector_store),
        default_dense_model=embedder.name,
    )
    settings = Settings(
        _env_file=None,
        environment=Environment.TEST,
        demo_read_only=demo_read_only,
        query_daily_budget_usd=query_daily_budget_usd,
        query_rate_limit_per_minute=query_rate_limit_per_minute,
        query_max_length=query_max_length,
        query_max_top_k=query_max_top_k,
        trusted_proxy_cidrs=trusted_proxy_cidrs,
    )
    app = create_app(settings)

    async def _override_query_service() -> QueryService:
        return query_svc

    app.dependency_overrides[get_query_service] = _override_query_service
    return TestClient(app), agent_repo


def test_demo_read_only_blocks_mutations_with_403() -> None:
    client, _ = _build_query_app(demo_read_only=True)

    ingest_resp = client.post("/api/v1/ingest", json={"corpus": "pg16-docs"})
    assert ingest_resp.status_code == 403
    assert ingest_resp.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    assert ingest_resp.json()["code"] == "demo_read_only"

    eval_resp = client.post(
        "/api/v1/evals/runs",
        json={"experiment_path": "eval/experiments/smoke.yaml"},
    )
    assert eval_resp.status_code == 403
    assert eval_resp.json()["code"] == "demo_read_only"

    approval_resp = client.post(
        f"/api/v1/approvals/{uuid4()}",
        json={"approved": True, "decided_by": "reviewer"},
    )
    assert approval_resp.status_code == 403
    assert approval_resp.json()["code"] == "demo_read_only"

    live_resp = client.get("/api/v1/health/live")
    assert live_resp.status_code == 200


async def test_sliding_window_rate_limiter_unit() -> None:
    now = 100.0
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0, clock=lambda: now)
    await limiter.check("1.2.3.4")
    await limiter.check("1.2.3.4")
    with pytest.raises(RateLimitError):
        await limiter.check("1.2.3.4")
    await limiter.check("5.6.7.8")
    now = 161.0
    await limiter.check("1.2.3.4")


def test_query_per_ip_rate_limit_returns_429() -> None:
    client, _ = _build_query_app(query_rate_limit_per_minute=2, trusted_proxy_cidrs="testclient")
    payload = {"query": "What is Redis?", "options": {"mode": "dense"}}

    assert (
        client.post(
            "/api/v1/query", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/query", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}
        ).status_code
        == 200
    )

    blocked = client.post("/api/v1/query", json=payload, headers={"X-Forwarded-For": "10.0.0.1"})
    assert blocked.status_code == 429
    assert blocked.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    assert blocked.json()["code"] == "rate_limit_exceeded"

    other_ip = client.post("/api/v1/query", json=payload, headers={"X-Forwarded-For": "10.0.0.2"})
    assert other_ip.status_code == 200


def test_query_length_and_top_k_caps() -> None:
    client, _ = _build_query_app(query_max_length=20, query_max_top_k=3)

    too_long = client.post("/api/v1/query", json={"query": "x" * 21})
    assert too_long.status_code == 422
    assert too_long.json()["code"] == "query_too_long"

    too_many = client.post(
        "/api/v1/query",
        json={"query": "short", "options": {"top_k": 5}},
    )
    assert too_many.status_code == 422
    assert too_many.json()["code"] == "top_k_too_large"


def test_daily_budget_cap_returns_429_and_canned_fallback() -> None:
    client, _ = _build_query_app(query_daily_budget_usd=1.0, initial_spend=1.0)

    uncanned = client.post("/api/v1/query", json={"query": "Explain MVCC visibility rules."})
    assert uncanned.status_code == 429
    assert uncanned.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)
    assert uncanned.json()["code"] == "daily_budget_exceeded"

    canned_answered = client.post(
        "/api/v1/query",
        json={"query": "When does PostgreSQL choose a bitmap scan over an index scan?"},
    )
    assert canned_answered.status_code == 200
    payload = AnswerPayload.model_validate(canned_answered.json())
    assert payload.status == AgentRunStatus.ANSWERED
    assert len(payload.citations) == 1

    canned_abstained = client.post(
        "/api/v1/query",
        json={"query": "How do I configure Redis cluster sharding?"},
    )
    assert canned_abstained.status_code == 200
    abstain_payload = AnswerPayload.model_validate(canned_abstained.json())
    assert abstain_payload.status == AgentRunStatus.ABSTAINED
    assert abstain_payload.abstain_reason == AbstainReason.OUT_OF_SCOPE
