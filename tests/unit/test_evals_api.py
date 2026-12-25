"""Unit tests for evaluation run HTTP endpoints (`POST /evals/runs`, `GET /evals/runs/{id}`)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from groundrag.api.app import create_app
from groundrag.api.deps import (
    EvalTaskContext,
    get_eval_service,
    get_eval_task_context,
)
from groundrag.api.errors import PROBLEM_MEDIA_TYPE
from groundrag.api.v1 import evals as evals_route
from groundrag.config import Environment, Settings
from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.evaluation.answer_metrics import CorrectnessJudgeOutput
from groundrag.evaluation.faithfulness import ClaimSupportItem, FaithfulnessJudgeOutput
from groundrag.llm.base import LLMParams, LLMResult
from groundrag.llm.fake import FakeLLM
from groundrag.retrieval.dense import DenseRetriever
from groundrag.schemas.agent import (
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    GradeEvidenceOutput,
    QueryClass,
)
from groundrag.schemas.eval import (
    CreateEvalRunRequest,
    EvalExperimentConfig,
    EvalRunAcceptedResponse,
    EvalRunDetailResponse,
    EvalRunMode,
    EvalRunStatus,
    LoadedEvalDataset,
)
from groundrag.schemas.ingestion import ChunkingConfigDTO, IngestRequest
from groundrag.services.eval_service import EvalService
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.query_service import QueryService
from groundrag.services.retrieval_service import RetrievalService
from groundrag.tools.calculator import CalculatorTool
from groundrag.tools.registry import ToolRegistry
from groundrag.tracing.base import NoopTracer
from tests.fakes import (
    InMemoryAgentRepository,
    InMemoryEvalRepository,
    InMemoryIndexRepository,
    InMemoryIngestionRepository,
    InMemoryVectorStore,
)

if TYPE_CHECKING:
    from pydantic import BaseModel
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


_PASSAGE_RE = re.compile(r'<passage[^>]*chunk_id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.DOTALL)


def _eval_responder(_system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    out: BaseModel | None = None
    if schema is ClassifyOutput:
        lower = user.lower()
        qclass = (
            QueryClass.OUT_OF_SCOPE
            if ("redis" in lower or "mysql" in lower)
            else QueryClass.FACTUAL
        )
        out = ClassifyOutput(query_class=qclass)
    elif schema is GradeEvidenceOutput:
        out = GradeEvidenceOutput(sufficient=True)
    elif schema is GenerateOutput:
        match = _PASSAGE_RE.search(user)
        if match is None:
            out = GenerateOutput(answer="No evidence.", citations=())
        else:
            cid = UUID(match.group(1))
            quote = " ".join(match.group(2).split()[:6])
            out = GenerateOutput(
                answer=f"Based on the documentation: {quote} [1].",
                citations=(DraftCitation(marker=1, chunk_id=cid, quote=quote),),
            )
    elif schema is FaithfulnessJudgeOutput:
        out = FaithfulnessJudgeOutput(
            claims=(ClaimSupportItem(claim="Supported claim.", supported=True),)
        )
    elif schema is CorrectnessJudgeOutput:
        out = CorrectnessJudgeOutput(correct=True, rationale="Matches reference.")
    return out if out is not None else schema.model_validate({})


class _DummySession:
    async def commit(self) -> None:
        return None


def _build_test_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_run: bool = False,
) -> tuple[TestClient, InMemoryEvalRepository]:
    ing_repo = InMemoryIngestionRepository()
    eval_repo = InMemoryEvalRepository(ing_repo)
    index_repo = InMemoryIndexRepository(ing_repo)
    agent_repo = InMemoryAgentRepository()
    embedder = FakeEmbedder()
    vector_store = InMemoryVectorStore()
    asyncio.run(
        IngestionService(ing_repo, corpora_root=Path("tests/fixtures/docs")).ingest_corpus(
            IngestRequest(corpus="pg_sample", chunking=ChunkingConfigDTO())
        )
    )
    asyncio.run(
        IndexingService(index_repo, embedder, vector_store).index_corpus(
            "pg_sample", ChunkingConfigDTO()
        )
    )
    dense_ret = DenseRetriever(embedder, vector_store)
    retrieval_svc = RetrievalService(
        index_repo,
        dense_ret,
        default_dense_model=embedder.name,
    )
    fake_llm = FakeLLM(responder=_eval_responder)
    query_svc = QueryService(
        agent_repo=agent_repo,
        index_repo=index_repo,
        llm=fake_llm,
        dense_retriever=dense_ret,
        default_dense_model=embedder.name,
        tools=ToolRegistry([CalculatorTool()]),
    )
    eval_svc = EvalService(eval_repo)

    settings = Settings(_env_file=None, environment=Environment.TEST)
    app = create_app(settings)

    async def _override_eval_service() -> EvalService:
        return eval_svc

    async def _direct_bg(
        *,
        session_factory: object,
        settings: object,
        embedder: object,
        sparse_embedder: object,
        reranker: object,
        vector_store: object,
        llm_client: object,
        judge_client: object,
        run_tracer: object,
        run_id: UUID,
        dataset_id: UUID,
        qid_map: dict[str, UUID],
        dataset: LoadedEvalDataset,
        config: EvalExperimentConfig,
        mode: EvalRunMode,
        collection_name: str | None,
    ) -> None:
        if fail_on_run:
            await eval_repo.fail_eval_run(run_id, finished_at=eval_svc._clock())
            return
        await eval_svc.execute_run(
            run_id=run_id,
            dataset_id=dataset_id,
            qid_map=qid_map,
            dataset=dataset,
            config=config,
            mode=mode,
            retrieval_service=retrieval_svc,
            query_service=query_svc,
            judge_llm=fake_llm,
            collection_name=collection_name,
        )

    def _override_ctx() -> EvalTaskContext:
        return EvalTaskContext(
            service=eval_svc,
            session=cast("AsyncSession", _DummySession()),
            session_factory=cast("async_sessionmaker[AsyncSession]", object()),
            settings=settings,
            embedder=embedder,
            sparse_embedder=FakeSparseEmbedder(),
            reranker=None,
            vector_store=vector_store,
            llm_client=fake_llm,
            judge_client=fake_llm,
            run_tracer=NoopTracer(),
        )

    monkeypatch.setattr(evals_route, "_run_background_eval", _direct_bg)
    app.dependency_overrides[get_eval_service] = _override_eval_service
    app.dependency_overrides[get_eval_task_context] = _override_ctx
    return TestClient(app), eval_repo


def test_launch_and_get_eval_run_from_experiment_path(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _build_test_app(monkeypatch)
    resp = client.post(
        "/api/v1/evals/runs",
        json={"experiment_path": "eval/experiments/smoke.yaml", "mode": "retrieval"},
    )
    assert resp.status_code == 202
    accepted = EvalRunAcceptedResponse.model_validate(resp.json())
    assert accepted.status == EvalRunStatus.RUNNING

    detail_resp = client.get(f"/api/v1/evals/runs/{accepted.run_id}")
    assert detail_resp.status_code == 200
    detail = EvalRunDetailResponse.model_validate(detail_resp.json())
    assert detail.run_id == accepted.run_id
    assert detail.status == EvalRunStatus.COMPLETED
    assert detail.metrics is not None
    assert detail.metrics.question_count == 10
    assert detail.metrics.answer_metrics is None


def test_launch_full_eval_run_with_inline_config(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _build_test_app(monkeypatch)
    cfg = EvalExperimentConfig(
        experiment_name="inline-smoke-full",
        dataset_name="eval_mini",
        dataset_version="0.1.0",
        dataset_path="tests/fixtures/eval_mini",
        corpus="pg_sample",
    )
    resp = client.post(
        "/api/v1/evals/runs",
        json={"config": cfg.model_dump(mode="json"), "mode": "full"},
    )
    assert resp.status_code == 202
    accepted = EvalRunAcceptedResponse.model_validate(resp.json())

    detail_resp = client.get(f"/api/v1/evals/runs/{accepted.run_id}")
    assert detail_resp.status_code == 200
    detail = EvalRunDetailResponse.model_validate(detail_resp.json())
    assert detail.status == EvalRunStatus.COMPLETED
    assert detail.metrics is not None
    assert detail.metrics.answer_metrics is not None


def test_launch_eval_run_validation_and_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _build_test_app(monkeypatch)

    neither = client.post("/api/v1/evals/runs", json={})
    assert neither.status_code == 422

    both = client.post(
        "/api/v1/evals/runs",
        json={
            "experiment_path": "eval/experiments/smoke.yaml",
            "config": EvalExperimentConfig(
                experiment_name="x",
                dataset_name="eval_mini",
                dataset_version="0.1.0",
                dataset_path="tests/fixtures/eval_mini",
                corpus="pg_sample",
            ).model_dump(mode="json"),
        },
    )
    assert both.status_code == 422

    missing_exp = client.post(
        "/api/v1/evals/runs",
        json={"experiment_path": "eval/experiments/does-not-exist.yaml"},
    )
    assert missing_exp.status_code == 404
    assert missing_exp.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)

    missing_run = client.get(f"/api/v1/evals/runs/{uuid4()}")
    assert missing_run.status_code == 404
    assert missing_run.headers["content-type"].startswith(PROBLEM_MEDIA_TYPE)


@pytest.mark.asyncio
async def test_eval_service_marks_failed_on_execution_error() -> None:
    ing_repo = InMemoryIngestionRepository()
    eval_repo = InMemoryEvalRepository(ing_repo)
    index_repo = InMemoryIndexRepository(ing_repo)
    svc = EvalService(eval_repo)

    req = CreateEvalRunRequest(experiment_path="eval/experiments/smoke.yaml", mode="full")
    run_id, dataset_id, qid_map, dataset, config = await svc.enqueue_run(req)

    retrieval_svc = RetrievalService(
        index_repo,
        DenseRetriever(FakeEmbedder(), InMemoryVectorStore()),
        default_dense_model="fake",
    )
    with pytest.raises(Exception, match="requires query_service"):
        await svc.execute_run(
            run_id=run_id,
            dataset_id=dataset_id,
            qid_map=qid_map,
            dataset=dataset,
            config=config,
            mode="full",
            retrieval_service=retrieval_svc,
            query_service=None,
            judge_llm=None,
        )

    detail = await svc.get_run(run_id)
    assert detail.status == EvalRunStatus.FAILED
    assert detail.finished_at is not None


@pytest.mark.asyncio
async def test_eval_service_forwards_judge_params() -> None:
    seen_params: list[LLMParams] = []

    class _RecordingJudge:
        def __init__(self, inner: FakeLLM) -> None:
            self._inner = inner

        async def generate_structured(
            self,
            *,
            system: str,
            user: str,
            schema: type[BaseModel],
            params: LLMParams,
        ) -> LLMResult[BaseModel]:
            seen_params.append(params)
            return await self._inner.generate_structured(
                system=system, user=user, schema=schema, params=params
            )

    ing_repo = InMemoryIngestionRepository()
    eval_repo = InMemoryEvalRepository(ing_repo)
    index_repo = InMemoryIndexRepository(ing_repo)
    agent_repo = InMemoryAgentRepository()
    embedder = FakeEmbedder()
    vector_store = InMemoryVectorStore()
    await IngestionService(ing_repo, corpora_root=Path("tests/fixtures/docs")).ingest_corpus(
        IngestRequest(corpus="pg_sample", chunking=ChunkingConfigDTO())
    )
    await IndexingService(index_repo, embedder, vector_store).index_corpus(
        "pg_sample", ChunkingConfigDTO()
    )
    dense_ret = DenseRetriever(embedder, vector_store)
    retrieval_svc = RetrievalService(index_repo, dense_ret, default_dense_model=embedder.name)
    fake_llm = FakeLLM(responder=_eval_responder)
    query_svc = QueryService(
        agent_repo=agent_repo,
        index_repo=index_repo,
        llm=fake_llm,
        dense_retriever=dense_ret,
        default_dense_model=embedder.name,
        tools=ToolRegistry([CalculatorTool()]),
    )
    svc = EvalService(eval_repo)
    cfg = EvalExperimentConfig(
        experiment_name="judge-params-check",
        dataset_name="eval_mini",
        dataset_version="0.1.0",
        dataset_path="tests/fixtures/eval_mini",
        corpus="pg_sample",
    )
    req = CreateEvalRunRequest(config=cfg, mode="full")
    run_id, dataset_id, qid_map, dataset, config = await svc.enqueue_run(req)
    custom_judge_params = LLMParams(temperature=0.0, max_tokens=1536, timeout_s=45.0)
    await svc.execute_run(
        run_id=run_id,
        dataset_id=dataset_id,
        qid_map=qid_map,
        dataset=dataset,
        config=config,
        mode="full",
        retrieval_service=retrieval_svc,
        query_service=query_svc,
        judge_llm=_RecordingJudge(fake_llm),  # type: ignore[arg-type]
        judge_params=custom_judge_params,
    )
    assert seen_params
    assert all(p.max_tokens == 1536 and p.timeout_s == 45.0 for p in seen_params)
