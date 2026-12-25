"""Approval service for resuming or rejecting pending consequential tool calls."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from groundrag.agent.nodes import (
    abstain_node,
    execute_tool_node,
    finalize_node,
    generate_node,
    validate_citations_node,
)
from groundrag.agent.policies import AgentPolicy
from groundrag.agent.state import AgentDeps, AgentState, StepRecord, ToolCallRecord
from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.llm.base import LLMClient, LLMParams
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunStatus,
    AnswerPayload,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalStatus,
    UsageInfo,
)
from groundrag.schemas.retrieval import RetrievalConfig

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from groundrag.repositories.agent_repo import AgentRepository
    from groundrag.retrieval.base import Retriever
    from groundrag.tools.registry import ToolRegistry
    from groundrag.tracing.base import RunTracer


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


class ApprovalService:
    """Handles `POST /api/v1/approvals/{tool_call_id}` with DB-backed restart safety."""

    def __init__(
        self,
        *,
        agent_repo: AgentRepository,
        llm: LLMClient,
        retriever: Retriever,
        tools: ToolRegistry,
        llm_model: str = "",
        policy: AgentPolicy | None = None,
        tracer: RunTracer | None = None,
        entailment_check: bool = False,
        verifier_llm: LLMClient | None = None,
        llm_params: LLMParams | None = None,
        verifier_llm_params: LLMParams | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._agent_repo = agent_repo
        self._llm = llm
        self._retriever = retriever
        self._tools = tools
        self._llm_model = llm_model
        self._policy = policy or AgentPolicy()
        self._tracer = tracer
        self._entailment_check = entailment_check
        self._verifier_llm = verifier_llm
        self._llm_params = llm_params
        self._verifier_llm_params = verifier_llm_params
        self._clock = clock

    async def decide(
        self,
        tool_call_id: UUID,
        decision: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResponse:
        """Approve or reject a pending tool call and resume execution from DB state."""
        started = time.perf_counter()
        updated_tc, run_id = await self._agent_repo.record_approval_decision(
            tool_call_id,
            approved=decision.approved,
            decided_by=decision.decided_by,
            decided_at=self._clock(),
        )
        trace = await self._agent_repo.get_run_trace(run_id)
        if trace is None:
            raise NotFoundError(f"Agent run '{run_id}' not found.")

        existing_steps = [
            StepRecord(
                ordinal=s.ordinal,
                node=s.node,
                input=s.input,
                output=s.output,
                latency_ms=s.latency_ms,
                error=s.error,
            )
            for s in trace.steps
        ]
        prev_len = len(existing_steps)

        if not decision.approved:
            rejected_step = StepRecord(
                ordinal=prev_len,
                node="approval_gate",
                input={"tool_call_id": str(tool_call_id), "tool": updated_tc.tool_name},
                output={"approval_status": ApprovalStatus.REJECTED.value},
                latency_ms=0,
            )
            usage = UsageInfo(
                latency_ms=trace.run.latency_ms,
                input_tokens=trace.run.input_tokens,
                output_tokens=trace.run.output_tokens,
                cost_usd=trace.run.cost_usd,
            )
            payload = AnswerPayload(
                run_id=run_id,
                status=AgentRunStatus.REJECTED,
                answer=f"Execution of tool '{updated_tc.tool_name}' was rejected.",
                citations=(),
                usage=usage,
            )
            await self._agent_repo.update_run_resumed(
                run_id=run_id,
                status=AgentRunStatus.REJECTED,
                answer=payload,
                latency_ms=trace.run.latency_ms,
                input_tokens=trace.run.input_tokens,
                output_tokens=trace.run.output_tokens,
                cost_usd=trace.run.cost_usd,
                new_steps=[rejected_step],
                citation_records=[],
            )
            return ApprovalDecisionResponse(
                tool_call_id=tool_call_id,
                approval_status=ApprovalStatus.REJECTED,
                run_id=run_id,
                answer=payload,
            )

        # Defense-in-depth: re-verify DB approval_status before executing consequential tool.
        if updated_tc.approval_status != ApprovalStatus.APPROVED:
            raise DomainValidationError("Tool call is not approved.")

        deps = AgentDeps(
            llm=self._llm,
            retriever=self._retriever,
            policy=self._policy,
            llm_params=self._llm_params or LLMParams(model=self._llm_model),
            tools=self._tools,
            entailment_check=self._entailment_check,
            verifier_llm=self._verifier_llm,
            verifier_llm_params=self._verifier_llm_params,
        )
        tc_record = ToolCallRecord(
            id=updated_tc.id,
            tool_name=updated_tc.tool_name,
            args=updated_tc.args,
            consequential=updated_tc.consequential,
            approval_status=updated_tc.approval_status,
            decided_by=updated_tc.decided_by,
        )
        state: AgentState = {
            "run_id": run_id,
            "query": trace.run.query,
            "active_query": trace.run.query,
            "query_class": trace.run.query_class,
            "retrieval_config": RetrievalConfig.model_validate(trace.run.retrieval_config),
            "pending_tool_call": tc_record,
            "tool_calls": [],
            "retrieved_chunks": [],
            "regeneration_count": 0,
            "steps": [
                *existing_steps,
                StepRecord(
                    ordinal=prev_len,
                    node="approval_gate",
                    input={"tool_call_id": str(tool_call_id), "tool": updated_tc.tool_name},
                    output={"approval_status": ApprovalStatus.APPROVED.value},
                    latency_ms=0,
                ),
            ],
            "prompt_versions": dict(trace.run.prompt_versions),
            "input_tokens": trace.run.input_tokens,
            "output_tokens": trace.run.output_tokens,
            "cost_usd": trace.run.cost_usd,
        }

        state.update(cast("AgentState", await execute_tool_node(state, deps)))
        for _ in range(self._policy.max_regenerations + 1):
            state.update(cast("AgentState", await generate_node(state, deps)))
            state.update(cast("AgentState", await validate_citations_node(state, deps)))
            if state.get("validation_valid", False):
                break
            total_tokens = state.get("input_tokens", 0) + state.get("output_tokens", 0)
            if total_tokens >= self._policy.max_tokens_per_run:
                state["abstain_reason"] = AbstainReason.BUDGET_EXCEEDED
                break
        if not state.get("validation_valid", False):
            state.update(cast("AgentState", await abstain_node(state, deps)))
        state.update(cast("AgentState", await finalize_node(state, deps)))

        extra_ms = max(0, int((time.perf_counter() - started) * 1000))
        total_ms = trace.run.latency_ms + extra_ms
        final_payload = state["payload"].model_copy(
            update={
                "usage": UsageInfo(
                    latency_ms=total_ms,
                    input_tokens=state.get("input_tokens", 0),
                    output_tokens=state.get("output_tokens", 0),
                    cost_usd=state.get("cost_usd", 0.0),
                )
            }
        )
        completed_tc = state["tool_calls"][0] if state.get("tool_calls") else None
        new_steps = state.get("steps", [])[prev_len:]

        await self._agent_repo.update_run_resumed(
            run_id=run_id,
            status=final_payload.status,
            answer=final_payload,
            latency_ms=total_ms,
            input_tokens=final_payload.usage.input_tokens,
            output_tokens=final_payload.usage.output_tokens,
            cost_usd=final_payload.usage.cost_usd,
            new_steps=new_steps,
            citation_records=state.get("citation_records", []),
            updated_tool_call=completed_tc,
        )
        if self._tracer is not None:
            refreshed = await self._agent_repo.get_run_trace(run_id)
            if refreshed is not None:
                await self._tracer.export_run(refreshed)

        return ApprovalDecisionResponse(
            tool_call_id=tool_call_id,
            approval_status=ApprovalStatus.APPROVED,
            run_id=run_id,
            answer=final_payload,
        )
