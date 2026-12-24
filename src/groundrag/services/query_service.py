"""Query orchestration service for `POST /api/v1/query` and `GET /api/v1/runs/{id}`."""

from __future__ import annotations

import shutil
import subprocess
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from langgraph.checkpoint.memory import MemorySaver

from groundrag.agent.graph import build_agent_graph
from groundrag.agent.policies import AgentPolicy
from groundrag.agent.state import AgentDeps, AgentState, StepRecord
from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.llm.base import LLMClient, LLMParams
from groundrag.retrieval.qdrant_store import DENSE_VECTOR_NAME
from groundrag.schemas.agent import (
    AgentRunDetailResponse,
    AgentRunStatus,
    AgentRunTraceResponse,
    AnswerPayload,
    PendingApprovalInfo,
    QueryClass,
    QueryRequest,
    UsageInfo,
)
from groundrag.schemas.retrieval import RetrievalConfig, RetrievalMode

if TYPE_CHECKING:
    from groundrag.repositories.agent_repo import AgentRepository
    from groundrag.repositories.index_repo import IndexRepository
    from groundrag.retrieval.dense import DenseRetriever
    from groundrag.retrieval.hybrid import HybridRetriever
    from groundrag.tools.registry import ToolRegistry
    from groundrag.tracing.base import RunTracer


def _resolve_git_sha() -> str:
    git_exe = shutil.which("git")
    if git_exe is None:
        return "unknown"
    try:
        out = subprocess.check_output(  # noqa: S603
            [git_exe, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


class QueryService:
    """Executes the LangGraph agent for `/query` and persists complete run traces."""

    def __init__(
        self,
        *,
        agent_repo: AgentRepository,
        index_repo: IndexRepository,
        llm: LLMClient,
        dense_retriever: DenseRetriever,
        hybrid_retriever: HybridRetriever | None = None,
        default_dense_model: str,
        llm_model: str = "",
        policy: AgentPolicy | None = None,
        tools: ToolRegistry | None = None,
        tracer: RunTracer | None = None,
        git_sha: str | None = None,
        entailment_check: bool = False,
        verifier_llm: LLMClient | None = None,
        llm_params: LLMParams | None = None,
        verifier_llm_params: LLMParams | None = None,
    ) -> None:
        self._agent_repo = agent_repo
        self._index_repo = index_repo
        self._llm = llm
        self._dense_retriever = dense_retriever
        self._hybrid_retriever = hybrid_retriever
        self._default_dense_model = default_dense_model
        self._llm_model = llm_model
        self._policy = policy or AgentPolicy()
        self._tools = tools
        self._tracer = tracer
        self._git_sha = git_sha or _resolve_git_sha()
        self._entailment_check = entailment_check
        self._verifier_llm = verifier_llm
        self._llm_params = llm_params
        self._verifier_llm_params = verifier_llm_params

    async def query(self, request: QueryRequest) -> AnswerPayload:
        """Run the LangGraph agent for `request`, persist trace, and return `AnswerPayload`."""
        started = time.perf_counter()
        if request.conversation_id is not None:
            await self._agent_repo.verify_conversation_exists(request.conversation_id)

        want_hybrid = request.options.mode == RetrievalMode.HYBRID
        if want_hybrid and self._hybrid_retriever is None:
            raise DomainValidationError(
                "Hybrid retrieval requested but sparse embedder is not enabled."
            )

        collection = await self._index_repo.get_ready_collection(
            collection_name=request.options.collection_name,
            dense_model=self._default_dense_model,
            require_sparse=want_hybrid,
        )
        if collection is None and request.options.collection_name is None:
            collection = await self._index_repo.get_ready_collection(require_sparse=want_hybrid)
        if collection is None:
            raise NotFoundError("No ready vector collection available. Run ingestion first.")

        if want_hybrid and collection.sparse_model is None:
            raise DomainValidationError(
                f"Collection '{collection.name}' does not have sparse vectors for hybrid search."
            )

        active_retriever = self._hybrid_retriever if want_hybrid else self._dense_retriever
        if active_retriever is None:  # pragma: no cover - guarded above
            raise DomainValidationError(
                "Hybrid retrieval requested but sparse embedder is not enabled."
            )

        retrieval_cfg = RetrievalConfig(
            collection_name=collection.name,
            top_k=request.options.top_k,
            mode=request.options.mode,
            rerank=request.options.rerank,
            dense_vector_name=DENSE_VECTOR_NAME if collection.sparse_model is not None else None,
            filters=request.filters,
        )

        run_id = uuid4()
        deps = AgentDeps(
            llm=self._llm,
            retriever=active_retriever,
            policy=self._policy,
            llm_params=self._llm_params or LLMParams(model=self._llm_model),
            tools=self._tools,
            entailment_check=self._entailment_check,
            verifier_llm=self._verifier_llm,
            verifier_llm_params=self._verifier_llm_params,
        )
        graph = build_agent_graph(deps, checkpointer=MemorySaver())
        initial_state: AgentState = {
            "run_id": run_id,
            "query": request.query,
            "active_query": request.query,
            "retrieval_config": retrieval_cfg,
            "retrieval_attempt": 0,
            "regeneration_count": 0,
            "tool_call_count": 0,
            "tool_calls": [],
            "steps": [],
            "all_passages": [],
            "prompt_versions": {},
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

        final_state = cast(
            "AgentState",
            await graph.ainvoke(
                initial_state,
                config={
                    "configurable": {"thread_id": str(run_id)},
                    "recursion_limit": self._policy.recursion_limit,
                },
            ),
        )
        total_ms = max(0, int((time.perf_counter() - started) * 1000))

        usage = UsageInfo(
            latency_ms=total_ms,
            input_tokens=final_state.get("input_tokens", 0),
            output_tokens=final_state.get("output_tokens", 0),
            cost_usd=final_state.get("cost_usd", 0.0),
        )
        pending_tc = final_state.get("pending_tool_call")
        steps: list[StepRecord] = list(final_state.get("steps", []))

        if "__interrupt__" in final_state and pending_tc is not None:
            status = AgentRunStatus.PENDING_APPROVAL
            payload = AnswerPayload(
                run_id=run_id,
                status=status,
                answer=(f"Approval required before executing tool '{pending_tc.tool_name}'."),
                citations=(),
                pending_approval=PendingApprovalInfo(
                    tool_call_id=pending_tc.id,
                    tool=pending_tc.tool_name,
                    args=pending_tc.args,
                    reason=pending_tc.reason,
                ),
                usage=usage,
            )
        else:
            status = final_state.get("status", AgentRunStatus.ABSTAINED)
            payload = final_state["payload"].model_copy(update={"usage": usage})

        await self._agent_repo.save_run_with_trace(
            run_id=run_id,
            conversation_id=request.conversation_id,
            query=request.query,
            query_class=final_state.get("query_class", QueryClass.FACTUAL),
            status=status,
            answer=payload,
            retrieval_config=retrieval_cfg.model_dump(mode="json"),
            agent_policy=self._policy.model_dump(mode="json"),
            model=final_state.get("model_used", self._llm_model or "unknown"),
            prompt_versions=final_state.get("prompt_versions", {}),
            latency_ms=total_ms,
            input_tokens=payload.usage.input_tokens,
            output_tokens=payload.usage.output_tokens,
            cost_usd=payload.usage.cost_usd,
            git_sha=self._git_sha,
            steps=steps,
            passages=final_state.get("all_passages", []),
            citation_records=final_state.get("citation_records", []),
            tool_calls=final_state.get("tool_calls", []),
            pending_tool_call=pending_tc if status == AgentRunStatus.PENDING_APPROVAL else None,
        )

        if self._tracer is not None:
            trace = await self._agent_repo.get_run_trace(run_id)
            if trace is not None:
                await self._tracer.export_run(trace)
        return payload

    async def get_run(self, run_id: UUID) -> AgentRunDetailResponse:
        """Fetch an agent run by id or raise NotFoundError."""
        run = await self._agent_repo.get_run(run_id)
        if run is None:
            raise NotFoundError(f"Agent run '{run_id}' not found.")
        return run

    async def get_run_trace(self, run_id: UUID) -> AgentRunTraceResponse:
        """Fetch an agent run with full trace or raise NotFoundError."""
        trace = await self._agent_repo.get_run_trace(run_id)
        if trace is None:
            raise NotFoundError(f"Agent run '{run_id}' not found.")
        return trace

    async def get_daily_spend_usd(self) -> float:
        """Return total recorded USD spend since UTC midnight."""
        now = datetime.now(tz=UTC)
        since = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return await self._agent_repo.get_daily_spend_usd(since)
