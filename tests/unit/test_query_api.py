"""Unit tests for QueryService and `/api/v1/query`, `/api/v1/runs/{id}` endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from groundrag.api.app import create_app
from groundrag.api.deps import get_query_service
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.errors import NotFoundError
from groundrag.llm.fake import FakeLLM
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever
from groundrag.schemas.agent import (
    AgentRunDetailResponse,
    AgentRunStatus,
    AgentRunTraceResponse,
    AgentStepDTO,
    AnswerPayload,
    CitationTraceDTO,
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    GradeEvidenceOutput,
    QueryClass,
    RetrievedPassageTraceDTO,
)
from groundrag.schemas.retrieval import (
    ChunkForIndexing,
    CollectionStatus,
    IndexCollectionDTO,
    RetrievalFilters,
    RetrievalStage,
    RetrievedChunk,
)
from groundrag.services.query_service import QueryService
from tests.fakes import InMemoryAgentRepository

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundrag.agent.state import PassageRecord, StepRecord


class _InMemoryAgentRepo:
    def __init__(self, *, existing_conversations: set[UUID] | None = None) -> None:
        self.conversations = existing_conversations or set()
        self.runs: dict[UUID, AgentRunDetailResponse] = {}
        self.traces: dict[UUID, AgentRunTraceResponse] = {}

    async def verify_conversation_exists(self, conversation_id: UUID) -> None:
        if conversation_id not in self.conversations:
            raise NotFoundError(f"Conversation '{conversation_id}' not found.")

    async def save_run_with_trace(
        self,
        *,
        run_id: UUID,
        conversation_id: UUID | None,
        query: str,
        query_class: QueryClass,
        status: AgentRunStatus,
        answer: AnswerPayload,
        retrieval_config: dict[str, object],
        agent_policy: dict[str, object],
        model: str,
        prompt_versions: dict[str, str],
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        git_sha: str,
        steps: Sequence[StepRecord],
        passages: Sequence[PassageRecord],
        citation_records: Sequence[dict[str, object]],
        error: str | None = None,
    ) -> None:
        now = datetime.now(tz=UTC)
        detail = AgentRunDetailResponse(
            id=run_id,
            conversation_id=conversation_id,
            query=query,
            query_class=query_class,
            status=status,
            answer=answer,
            retrieval_config=retrieval_config,
            agent_policy=agent_policy,
            model=model,
            prompt_versions=prompt_versions,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            trace_id=str(run_id),
            error=error,
            git_sha=git_sha,
            created_at=now,
        )
        self.runs[run_id] = detail
        self.traces[run_id] = AgentRunTraceResponse(
            run=detail,
            steps=tuple(
                AgentStepDTO(
                    ordinal=s.ordinal,
                    node=s.node,
                    input=s.input,
                    output=s.output,
                    latency_ms=s.latency_ms,
                    error=s.error,
                    created_at=now,
                )
                for s in steps
            ),
            retrieved_passages=tuple(
                RetrievedPassageTraceDTO(
                    chunk_id=p.chunk_id,
                    rank=p.rank,
                    score=p.score,
                    stage=p.stage,
                    attempt=p.attempt,
                )
                for p in passages
            ),
            citations=tuple(
                CitationTraceDTO(
                    chunk_id=UUID(str(c["chunk_id"])),
                    ordinal=int(str(c["ordinal"])),
                    quote=str(c["quote"]),
                    claim_text=str(c.get("claim_text", "")),
                    validated=bool(c["validated"]),
                    validation_method=str(c["validation_method"]),
                )
                for c in citation_records
            ),
        )

    async def get_run(self, run_id: UUID) -> AgentRunDetailResponse | None:
        return self.runs.get(run_id)

    async def get_run_trace(self, run_id: UUID) -> AgentRunTraceResponse | None:
        return self.traces.get(run_id)


class _InMemoryIndexRepo:
    def __init__(self, col: IndexCollectionDTO | None) -> None:
        self._col = col

    async def get_chunking_config_id(self, config_hash: str) -> UUID | None:
        _ = config_hash
        return None

    async def list_indexable_chunks(
        self,
        corpus_name: str | None,
        chunking_config_id: UUID,
    ) -> list[ChunkForIndexing]:
        _ = corpus_name, chunking_config_id
        return []

    async def upsert_index_collection(
        self,
        *,
        name: str,
        chunking_config_id: UUID,
        dense_model: str,
        dense_dim: int,
        sparse_model: str | None,
        chunk_count: int,
        status: CollectionStatus,
        built_at: datetime,
    ) -> IndexCollectionDTO:
        _ = (
            name,
            chunking_config_id,
            dense_model,
            dense_dim,
            sparse_model,
            chunk_count,
            status,
            built_at,
        )
        assert self._col is not None
        return self._col

    async def mark_documents_indexed(self, document_ids: Sequence[UUID]) -> None:
        _ = document_ids

    async def get_ready_collection(
        self,
        *,
        collection_name: str | None = None,
        dense_model: str | None = None,
        require_sparse: bool = False,
    ) -> IndexCollectionDTO | None:
        _ = collection_name, dense_model, require_sparse
        return self._col


class _StubVectorStore:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def ensure_collection(
        self,
        collection_name: str,
        dim: int,
        *,
        sparse: bool = False,
        recreate: bool = False,
    ) -> None:
        _ = collection_name, dim, sparse, recreate

    async def upsert_chunks(
        self,
        collection_name: str,
        points: Sequence[object],
        *,
        batch_size: int = 64,
    ) -> int:
        _ = collection_name, points, batch_size
        return 0

    async def search_dense(
        self,
        collection_name: str,
        query_vector: list[float],
        *,
        top_k: int,
        filters: RetrievalFilters,
        dense_vector_name: str | None = None,
    ) -> list[RetrievedChunk]:
        _ = collection_name, query_vector, top_k, filters, dense_vector_name
        return self._chunks

    async def search_hybrid(
        self,
        collection_name: str,
        dense_vector: list[float],
        sparse_vector: object,
        *,
        top_k: int,
        k_prefetch: int,
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        _ = collection_name, dense_vector, sparse_vector, top_k, k_prefetch, filters
        return self._chunks


def test_query_and_runs_endpoints_roundtrip() -> None:
    chunk_id = uuid4()
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=uuid4(),
        score=0.95,
        rank=1,
        stage=RetrievalStage.FUSED,
        text="PostgreSQL chooses a bitmap scan when multiple index conditions are combined.",
        document_title="11.5 Combining Multiple Indexes",
        section_path=("Chapter 11", "11.5"),
        source_uri="https://www.postgresql.org/docs/16/indexes-bitmap-scans.html",
    )
    col = IndexCollectionDTO(
        id=uuid4(),
        name="chunks__abcd1234__bge-small__bm25",
        chunking_config_id=uuid4(),
        dense_model="fake",
        dense_dim=384,
        sparse_model="fake",
        chunk_count=1,
        built_at=datetime.now(tz=UTC),
        status=CollectionStatus.READY,
    )
    llm = FakeLLM(
        [
            ClassifyOutput(query_class=QueryClass.FACTUAL),
            GradeEvidenceOutput(sufficient=True),
            GenerateOutput(
                answer=(
                    "PostgreSQL uses a bitmap scan when combining multiple index conditions [1]."
                ),
                citations=(
                    DraftCitation(
                        marker=1,
                        chunk_id=chunk_id,
                        quote="PostgreSQL chooses a bitmap scan when multiple index conditions",
                    ),
                ),
            ),
        ]
    )
    store = _StubVectorStore([chunk])
    dense = DenseRetriever(FakeEmbedder(), store)
    hybrid = HybridRetriever(FakeEmbedder(), FakeSparseEmbedder(), store)
    service = QueryService(
        agent_repo=InMemoryAgentRepository(),
        index_repo=_InMemoryIndexRepo(col),
        llm=llm,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        default_dense_model="fake",
        llm_model="fake-llm",
    )

    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    app.dependency_overrides[get_query_service] = lambda: service
    client = TestClient(app)

    resp = client.post(
        "/api/v1/query",
        json={"query": "When does PostgreSQL choose a bitmap scan?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert len(body["citations"]) == 1
    run_id = body["run_id"]

    run_resp = client.get(f"/api/v1/runs/{run_id}")
    assert run_resp.status_code == 200
    assert run_resp.json()["id"] == run_id

    trace_resp = client.get(f"/api/v1/runs/{run_id}/trace")
    assert trace_resp.status_code == 200
    trace_body = trace_resp.json()
    assert len(trace_body["steps"]) == 6
    assert len(trace_body["retrieved_passages"]) == 1
    assert len(trace_body["citations"]) == 1
    assert trace_body["citations"][0]["validated"] is True

    missing_resp = client.get(f"/api/v1/runs/{uuid4()}")
    assert missing_resp.status_code == 404
    assert missing_resp.headers["content-type"].startswith("application/problem+json")


def test_query_rejects_unknown_filter_key_and_missing_collection() -> None:
    service = QueryService(
        agent_repo=InMemoryAgentRepository(),
        index_repo=_InMemoryIndexRepo(None),
        llm=FakeLLM(),
        dense_retriever=DenseRetriever(FakeEmbedder(), _StubVectorStore([])),
        hybrid_retriever=HybridRetriever(
            FakeEmbedder(), FakeSparseEmbedder(), _StubVectorStore([])
        ),
        default_dense_model="fake",
    )
    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    app.dependency_overrides[get_query_service] = lambda: service
    client = TestClient(app)

    bad_filter = client.post(
        "/api/v1/query",
        json={"query": "hello", "filters": {"unknown_key": ["x"]}},
    )
    assert bad_filter.status_code == 422

    no_col = client.post("/api/v1/query", json={"query": "hello"})
    assert no_col.status_code == 404
