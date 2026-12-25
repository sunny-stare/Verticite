"""Unit tests for tool branch, approval interrupt/restart, policy cap, and Langfuse tracer."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from groundrag.agent.graph import build_agent_graph
from groundrag.agent.nodes.execute_tool import execute_tool_node
from groundrag.agent.policies import AgentPolicy
from groundrag.agent.state import AgentDeps, AgentState, ToolCallRecord
from groundrag.api.app import create_app
from groundrag.api.deps import get_approval_service, get_query_service
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.errors import ConflictError, DomainValidationError
from groundrag.llm.base import LLMParams, LLMResult
from groundrag.llm.fake import FakeLLM
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunStatus,
    AgentRunTraceResponse,
    ApprovalDecisionRequest,
    ApprovalStatus,
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    QueryClass,
    QueryRequest,
    ToolSelectionOutput,
)
from groundrag.schemas.retrieval import (
    CollectionStatus,
    IndexCollectionDTO,
    RetrievalConfig,
    RetrievalFilters,
)
from groundrag.services.approval_service import ApprovalService
from groundrag.services.query_service import QueryService
from groundrag.tools.calculator import CalculatorTool
from groundrag.tools.consequential import CreateTicketTool
from groundrag.tools.registry import ToolRegistry
from groundrag.tracing.langfuse_tracer import LangfuseTracer
from tests.fakes import InMemoryAgentRepository

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from pydantic import BaseModel


class _DummyIndexRepo:
    def __init__(self) -> None:
        self._col = IndexCollectionDTO(
            id=uuid4(),
            name="col_1",
            chunking_config_id=uuid4(),
            dense_model="fake",
            dense_dim=64,
            sparse_model="fake",
            chunk_count=1,
            built_at=datetime.now(tz=UTC),
            status=CollectionStatus.READY,
        )

    async def get_ready_collection(
        self,
        *,
        collection_name: str | None = None,
        dense_model: str | None = None,
        require_sparse: bool = False,
    ) -> IndexCollectionDTO | None:
        _ = collection_name, dense_model, require_sparse
        return self._col


class _EmptyStore:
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
    ) -> list[object]:
        _ = collection_name, query_vector, top_k, filters, dense_vector_name
        return []

    async def search_hybrid(
        self,
        collection_name: str,
        dense_vector: list[float],
        sparse_vector: object,
        *,
        top_k: int,
        k_prefetch: int,
        filters: RetrievalFilters,
    ) -> list[object]:
        _ = collection_name, dense_vector, sparse_vector, top_k, k_prefetch, filters
        return []


def _tool_responder(tool_name: str, args: dict[str, object], answer_fmt: str) -> FakeLLM:
    def _respond(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ClassifyOutput:
            return ClassifyOutput(query_class=QueryClass.CALCULATION)
        if schema is ToolSelectionOutput:
            return ToolSelectionOutput(tool_name=tool_name, args=args, reason="User requested.")
        if schema is GenerateOutput:
            m = re.search(r'tool_call_id="([^"]+)"[^>]*>\n(.*?)\n</tool_result>', user, re.DOTALL)
            assert m is not None
            tc_id = m.group(1)
            summary = m.group(2).strip()
            return GenerateOutput(
                answer=f"{answer_fmt}: {summary} [1].",
                citations=(
                    DraftCitation(
                        marker=1,
                        tool_call_id=cast("UUID", tc_id),
                        quote=summary,
                    ),
                ),
            )
        raise AssertionError(f"Unexpected schema {schema}")

    return FakeLLM(responder=_respond)


async def test_calculator_tool_branch_and_citation_end_to_end() -> None:
    repo = InMemoryAgentRepository()
    store = _EmptyStore()
    dense = DenseRetriever(FakeEmbedder(), store)  # type: ignore[arg-type]
    hybrid = HybridRetriever(FakeEmbedder(), FakeSparseEmbedder(), store)  # type: ignore[arg-type]
    registry = ToolRegistry([CalculatorTool()])
    llm = _tool_responder("calculator", {"expression": "16 * 8"}, "The result is")

    svc = QueryService(
        agent_repo=repo,
        index_repo=_DummyIndexRepo(),  # type: ignore[arg-type]
        llm=llm,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        default_dense_model="fake",
        tools=registry,
    )
    payload = await svc.query(QueryRequest(query="What is 16 * 8?"))
    assert payload.status == AgentRunStatus.ANSWERED
    assert "128" in payload.answer
    assert payload.citations[0].tool_call_id is not None

    trace = await svc.get_run_trace(payload.run_id)
    assert [s.node for s in trace.steps] == [
        "classify",
        "tools",
        "approval_gate",
        "execute_tool",
        "generate",
        "validate_citations",
        "finalize",
    ]
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0].approval_status == ApprovalStatus.NOT_REQUIRED


async def test_tool_call_count_capped_by_policy() -> None:
    store = _EmptyStore()
    dense = DenseRetriever(FakeEmbedder(), store)  # type: ignore[arg-type]
    llm = FakeLLM([ClassifyOutput(query_class=QueryClass.CALCULATION)])
    deps = AgentDeps(
        llm=llm,
        retriever=dense,
        policy=AgentPolicy(max_tool_calls=0),
        llm_params=LLMParams(),
        tools=ToolRegistry([CalculatorTool()]),
    )
    graph = build_agent_graph(deps)
    final = cast(
        "AgentState",
        await graph.ainvoke(
            {
                "run_id": uuid4(),
                "query": "What is 2+2?",
                "active_query": "What is 2+2?",
                "retrieval_config": RetrievalConfig(collection_name="col_1"),
                "tool_call_count": 0,
                "steps": [],
            }
        ),
    )
    assert final["payload"].status == AgentRunStatus.ABSTAINED
    assert final["payload"].abstain_reason == AbstainReason.BUDGET_EXCEEDED


async def test_consequential_tool_blocked_without_approval_and_resumes_after_restart() -> None:
    # Direct unit guard: execute_tool_node rejects unapproved consequential tool
    unapproved = ToolCallRecord(
        id=uuid4(),
        tool_name="create_ticket",
        args={"title": "Fix", "description": "Desc", "priority": "low"},
        consequential=True,
        approval_status=ApprovalStatus.PENDING,
    )
    store = _EmptyStore()
    dense = DenseRetriever(FakeEmbedder(), store)  # type: ignore[arg-type]
    deps = AgentDeps(
        llm=FakeLLM(),
        retriever=dense,
        policy=AgentPolicy(),
        llm_params=LLMParams(),
        tools=ToolRegistry([CreateTicketTool()]),
    )
    with pytest.raises(DomainValidationError, match="without approval"):
        await execute_tool_node({"pending_tool_call": unapproved, "steps": []}, deps)

    # Full pause -> restart -> approve -> resume flow
    repo = InMemoryAgentRepository()
    hybrid = HybridRetriever(FakeEmbedder(), FakeSparseEmbedder(), store)  # type: ignore[arg-type]
    registry = ToolRegistry([CreateTicketTool()])
    llm = _tool_responder(
        "create_ticket",
        {"title": "Doc typo", "description": "Fix MVCC typo", "priority": "medium"},
        "Ticket created",
    )

    svc1 = QueryService(
        agent_repo=repo,
        index_repo=_DummyIndexRepo(),  # type: ignore[arg-type]
        llm=llm,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        default_dense_model="fake",
        tools=registry,
    )
    paused = await svc1.query(QueryRequest(query="Create a ticket for the MVCC doc typo"))
    assert paused.status == AgentRunStatus.PENDING_APPROVAL
    assert paused.pending_approval is not None
    tc_id = paused.pending_approval.tool_call_id

    # Simulate process restart: brand-new ApprovalService with only DB repo
    approval_svc = ApprovalService(
        agent_repo=repo,
        llm=llm,
        retriever=dense,
        tools=registry,
    )
    resumed = await approval_svc.decide(
        tc_id, ApprovalDecisionRequest(approved=True, decided_by="alice")
    )
    assert resumed.approval_status == ApprovalStatus.APPROVED
    assert resumed.answer.status == AgentRunStatus.ANSWERED
    assert "TICKET-" in resumed.answer.answer

    with pytest.raises(ConflictError):
        await approval_svc.decide(
            tc_id, ApprovalDecisionRequest(approved=False, decided_by="alice")
        )


async def test_consequential_tool_rejection_via_api() -> None:
    repo = InMemoryAgentRepository()
    store = _EmptyStore()
    dense = DenseRetriever(FakeEmbedder(), store)  # type: ignore[arg-type]
    hybrid = HybridRetriever(FakeEmbedder(), FakeSparseEmbedder(), store)  # type: ignore[arg-type]
    registry = ToolRegistry([CreateTicketTool()])
    llm = _tool_responder(
        "create_ticket",
        {"title": "T1", "description": "D1", "priority": "low"},
        "Created",
    )
    query_svc = QueryService(
        agent_repo=repo,
        index_repo=_DummyIndexRepo(),  # type: ignore[arg-type]
        llm=llm,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        default_dense_model="fake",
        tools=registry,
    )
    approval_svc = ApprovalService(
        agent_repo=repo,
        llm=llm,
        retriever=dense,
        tools=registry,
    )

    app = create_app(Settings(_env_file=None, environment=Environment.TEST))
    app.dependency_overrides[get_query_service] = lambda: query_svc
    app.dependency_overrides[get_approval_service] = lambda: approval_svc
    client = TestClient(app)

    q_resp = client.post("/api/v1/query", json={"query": "Create a ticket"})
    assert q_resp.status_code == 200
    tc_id = q_resp.json()["pending_approval"]["tool_call_id"]

    a_resp = client.post(
        f"/api/v1/approvals/{tc_id}",
        json={"approved": False, "decided_by": "bob"},
    )
    assert a_resp.status_code == 200
    assert a_resp.json()["approval_status"] == "rejected"
    assert a_resp.json()["answer"]["status"] == "rejected"


async def test_langfuse_tracer_exports_and_fails_safe() -> None:
    captured: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("Basic ")
        captured.append({"url": str(request.url)})
        return httpx.Response(200, json={"successes": []})

    http = httpx.AsyncClient(
        base_url="https://cloud.langfuse.com", transport=httpx.MockTransport(_handler)
    )
    tracer = LangfuseTracer(
        public_key="pk-test",
        secret_key=SecretStr("sk-test"),
        http_client=http,
    )
    repo = InMemoryAgentRepository()
    store = _EmptyStore()
    dense = DenseRetriever(FakeEmbedder(), store)  # type: ignore[arg-type]
    hybrid = HybridRetriever(FakeEmbedder(), FakeSparseEmbedder(), store)  # type: ignore[arg-type]
    llm = _tool_responder("calculator", {"expression": "2+2"}, "Result")
    svc = QueryService(
        agent_repo=repo,
        index_repo=_DummyIndexRepo(),  # type: ignore[arg-type]
        llm=llm,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        default_dense_model="fake",
        tools=ToolRegistry([CalculatorTool()]),
        tracer=tracer,
    )
    payload = await svc.query(QueryRequest(query="What is 2+2?"))
    assert len(captured) == 1

    # Missing keys fails safe without raising
    trace = cast("AgentRunTraceResponse", await repo.get_run_trace(payload.run_id))
    noop_lf = LangfuseTracer(public_key="", secret_key=SecretStr(""), http_client=http)
    await noop_lf.export_run(trace)
    await http.aclose()


async def test_approval_service_abstain_budget_exceeded() -> None:
    repo = InMemoryAgentRepository()
    store = _EmptyStore()
    dense = DenseRetriever(FakeEmbedder(), store)  # type: ignore[arg-type]
    hybrid = HybridRetriever(FakeEmbedder(), FakeSparseEmbedder(), store)  # type: ignore[arg-type]
    registry = ToolRegistry([CreateTicketTool()])

    def _bad_gen(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ClassifyOutput:
            return ClassifyOutput(query_class=QueryClass.CALCULATION)
        if schema is ToolSelectionOutput:
            return ToolSelectionOutput(
                tool_name="create_ticket",
                args={"title": "T", "description": "D", "priority": "low"},
                reason="Needed.",
            )
        if schema is GenerateOutput:
            m = re.search(r'tool_call_id="([^"]+)"[^>]*>\n(.*?)\n</tool_result>', user, re.DOTALL)
            assert m is not None
            return GenerateOutput(
                answer="Bad citation [1].",
                citations=(
                    DraftCitation(
                        marker=1,
                        tool_call_id=cast("UUID", m.group(1)),
                        quote="quote not in summary",
                    ),
                ),
            )
        raise AssertionError(f"Unexpected schema {schema}")

    llm = FakeLLM(responder=_bad_gen)
    query_svc = QueryService(
        agent_repo=repo,
        index_repo=_DummyIndexRepo(),  # type: ignore[arg-type]
        llm=llm,
        dense_retriever=dense,
        hybrid_retriever=hybrid,
        default_dense_model="fake",
        tools=registry,
        policy=AgentPolicy(max_tokens_per_run=1000, max_regenerations=2),
    )
    paused = await query_svc.query(QueryRequest(query="Create ticket"))
    assert paused.pending_approval is not None
    tc_id = paused.pending_approval.tool_call_id

    # Force budget exhaustion by returning > max_tokens_per_run on the first post-approval call.
    class _HeavyLLM:
        def __init__(self, inner: FakeLLM) -> None:
            self._inner = inner
            self.calls = 0

        async def generate_structured(
            self,
            *,
            system: str,
            user: str,
            schema: type[BaseModel],
            params: LLMParams,
        ) -> LLMResult[BaseModel]:
            self.calls += 1
            res = await self._inner.generate_structured(
                system=system, user=user, schema=schema, params=params
            )
            return res.model_copy(update={"input_tokens": 1200, "output_tokens": 50})

    heavy = _HeavyLLM(llm)
    approval_svc_heavy = ApprovalService(
        agent_repo=repo,
        llm=heavy,  # type: ignore[arg-type]
        retriever=dense,
        tools=registry,
        policy=AgentPolicy(max_tokens_per_run=1000, max_regenerations=2),
    )
    resumed = await approval_svc_heavy.decide(
        tc_id, ApprovalDecisionRequest(approved=True, decided_by="alice")
    )
    assert resumed.answer.status == AgentRunStatus.ABSTAINED
    assert resumed.answer.abstain_reason == AbstainReason.BUDGET_EXCEEDED
    assert heavy.calls == 1
