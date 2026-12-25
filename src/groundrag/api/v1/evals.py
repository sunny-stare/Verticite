"""Evaluation run API endpoints (`POST /evals/runs`, `GET /evals/runs/{run_id}`)."""

from typing import TYPE_CHECKING, Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, status

from groundrag.agent.policies import AgentPolicy
from groundrag.api.auth import require_scope
from groundrag.api.demo_guard import require_writable
from groundrag.api.deps import (
    EvalTaskContext,
    build_default_tool_registry,
    get_eval_service,
    get_eval_task_context,
)
from groundrag.llm.base import LLMParams
from groundrag.repositories.agent_repo import SqlAlchemyAgentRepository
from groundrag.repositories.eval_repo import SqlAlchemyEvalRepository
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever
from groundrag.schemas.eval import (
    CreateEvalRunRequest,
    EvalExperimentConfig,
    EvalRunAcceptedResponse,
    EvalRunDetailResponse,
    EvalRunMode,
    LoadedEvalDataset,
)
from groundrag.services.eval_service import EvalService
from groundrag.services.query_service import QueryService
from groundrag.services.retrieval_service import RetrievalService

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from groundrag.config import Settings
    from groundrag.embeddings.base import Embedder, SparseEmbedder
    from groundrag.llm.base import LLMClient
    from groundrag.retrieval.base import VectorStore
    from groundrag.retrieval.rerank import Reranker
    from groundrag.tracing.base import RunTracer

router = APIRouter(prefix="/evals", tags=["evals"])


async def _run_background_eval(
    *,
    session_factory: "async_sessionmaker[AsyncSession]",
    settings: "Settings",
    embedder: "Embedder",
    sparse_embedder: "SparseEmbedder | None",
    reranker: "Reranker | None",
    vector_store: "VectorStore",
    llm_client: "LLMClient",
    judge_client: "LLMClient",
    run_tracer: "RunTracer",
    run_id: UUID,
    dataset_id: UUID,
    qid_map: dict[str, UUID],
    dataset: LoadedEvalDataset,
    config: EvalExperimentConfig,
    mode: EvalRunMode,
    collection_name: str | None,
) -> None:
    async with session_factory() as bg_session:
        svc = EvalService(SqlAlchemyEvalRepository(bg_session))
        index_repo = SqlAlchemyIndexRepository(bg_session)
        dense_ret = DenseRetriever(embedder, vector_store, reranker=reranker)
        hybrid_ret = (
            HybridRetriever(embedder, sparse_embedder, vector_store, reranker=reranker)
            if sparse_embedder is not None
            else None
        )
        retrieval_service = RetrievalService(
            index_repo,
            dense_ret,
            hybrid_retriever=hybrid_ret,
            default_dense_model=settings.embedding_model,
        )
        query_service: QueryService | None = None
        if mode == "full":
            policy = AgentPolicy(
                min_score_threshold=config.min_score_threshold,
                min_chunks_for_evidence=config.min_chunks_for_evidence,
            )
            query_service = QueryService(
                agent_repo=SqlAlchemyAgentRepository(bg_session),
                index_repo=index_repo,
                llm=llm_client,
                dense_retriever=dense_ret,
                hybrid_retriever=hybrid_ret,
                default_dense_model=settings.embedding_model,
                llm_model=settings.llm_model,
                policy=policy,
                tools=build_default_tool_registry(bg_session),
                tracer=run_tracer,
                entailment_check=settings.citation_entailment_check,
                verifier_llm=(judge_client if settings.citation_entailment_check else None),
                llm_params=LLMParams(
                    model=settings.llm_model,
                    max_tokens=settings.llm_max_tokens,
                    timeout_s=settings.llm_timeout_s,
                ),
                verifier_llm_params=LLMParams(
                    temperature=0.0,
                    max_tokens=settings.verifier_max_tokens,
                    timeout_s=settings.llm_timeout_s,
                ),
            )
        try:
            await svc.execute_run(
                run_id=run_id,
                dataset_id=dataset_id,
                qid_map=qid_map,
                dataset=dataset,
                config=config,
                mode=mode,
                retrieval_service=retrieval_service,
                query_service=query_service,
                judge_llm=judge_client,
                judge_params=LLMParams(
                    temperature=0.0,
                    max_tokens=settings.verifier_max_tokens,
                    timeout_s=settings.llm_timeout_s,
                ),
                collection_name=collection_name,
            )
            await bg_session.commit()
        except Exception:
            await bg_session.commit()
            raise


@router.post(
    "/runs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=EvalRunAcceptedResponse,
    dependencies=[Depends(require_writable), Depends(require_scope("admin"))],
)
async def launch_eval_run(
    body: CreateEvalRunRequest,
    background_tasks: BackgroundTasks,
    ctx: Annotated[EvalTaskContext, Depends(get_eval_task_context)],
) -> EvalRunAcceptedResponse:
    """Validate config & dataset, create an eval run, and execute it in the background."""
    run_id, dataset_id, qid_map, dataset, config = await ctx.service.enqueue_run(body)
    await ctx.session.commit()
    background_tasks.add_task(
        _run_background_eval,
        session_factory=ctx.session_factory,
        settings=ctx.settings,
        embedder=ctx.embedder,
        sparse_embedder=ctx.sparse_embedder,
        reranker=ctx.reranker,
        vector_store=ctx.vector_store,
        llm_client=ctx.llm_client,
        judge_client=ctx.judge_client,
        run_tracer=ctx.run_tracer,
        run_id=run_id,
        dataset_id=dataset_id,
        qid_map=qid_map,
        dataset=dataset,
        config=config,
        mode=body.mode,
        collection_name=body.collection_name,
    )
    return EvalRunAcceptedResponse(run_id=run_id)


@router.get("/runs/{run_id}", response_model=EvalRunDetailResponse)
async def get_eval_run(
    run_id: UUID,
    service: Annotated[EvalService, Depends(get_eval_service)],
) -> EvalRunDetailResponse:
    """Return status, config, and aggregate metrics for an evaluation run."""
    return await service.get_run(run_id)
