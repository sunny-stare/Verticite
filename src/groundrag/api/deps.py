"""FastAPI dependency providers and infrastructure readiness probes."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Protocol, cast

import httpx
from fastapi import Depends, Request

from groundrag.db.session import check_database_health
from groundrag.embeddings.base import Embedder, SparseEmbedder
from groundrag.errors import DependencyUnavailableError
from groundrag.llm.base import LLMClient, LLMParams
from groundrag.logging import get_logger
from groundrag.repositories.agent_repo import (
    PostgresDocLookupProvider,
    SqlAlchemyAgentRepository,
)
from groundrag.repositories.eval_repo import SqlAlchemyEvalRepository
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository
from groundrag.retrieval.base import VectorStore
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever
from groundrag.retrieval.rerank import Reranker
from groundrag.services.approval_service import ApprovalService
from groundrag.services.eval_service import EvalService
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.query_service import QueryService
from groundrag.services.retrieval_service import RetrievalService
from groundrag.tools.calculator import CalculatorTool
from groundrag.tools.consequential import CreateTicketTool
from groundrag.tools.doc_lookup import DocLookupTool
from groundrag.tools.registry import ToolRegistry
from groundrag.tracing.base import NoopTracer, RunTracer

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

    from groundrag.config import Settings

_log = get_logger(__name__)


class ReadinessProbe(Protocol):
    """Health readiness probe contract for a single backing service."""

    async def check(self) -> None:
        """Raise DependencyUnavailableError if the dependency is not ready."""
        ...


class PostgresReadinessProbe:
    """Checks PostgreSQL readiness via bounded SELECT 1."""

    def __init__(self, engine: "AsyncEngine", *, timeout_s: float = 2.0) -> None:
        self._engine = engine
        self._timeout_s = timeout_s

    async def check(self) -> None:
        """Verify PostgreSQL accepts queries."""
        await check_database_health(self._engine, timeout_s=self._timeout_s)


class QdrantReadinessProbe:
    """Checks Qdrant readiness via its /readyz HTTP endpoint."""

    def __init__(self, client: httpx.AsyncClient, *, timeout_s: float = 2.0) -> None:
        self._client = client
        self._timeout_s = timeout_s

    async def check(self) -> None:
        """Verify Qdrant responds 200 on /readyz."""
        try:
            response = await self._client.get("/readyz", timeout=self._timeout_s)
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            _log.warning("qdrant_health_check_failed", error_type=type(exc).__name__)
            raise DependencyUnavailableError("qdrant") from exc
        if response.status_code != httpx.codes.OK:
            _log.warning("qdrant_health_check_unhealthy", status_code=response.status_code)
            raise DependencyUnavailableError("qdrant")


def get_settings(request: Request) -> "Settings":
    """Return application settings from app state."""
    return cast("Settings", request.app.state.settings)


def get_postgres_probe(request: Request) -> ReadinessProbe:
    """Return the PostgreSQL readiness probe from app state."""
    return cast("ReadinessProbe", request.app.state.postgres_probe)


def get_qdrant_probe(request: Request) -> ReadinessProbe:
    """Return the Qdrant readiness probe from app state."""
    return cast("ReadinessProbe", request.app.state.qdrant_probe)


def get_session_factory(request: Request) -> "async_sessionmaker[AsyncSession]":
    """Return async SQLAlchemy session factory from app state."""
    return cast("async_sessionmaker[AsyncSession]", request.app.state.session_factory)


async def get_db_session(
    session_factory: Annotated["async_sessionmaker[AsyncSession]", Depends(get_session_factory)],
) -> AsyncIterator["AsyncSession"]:
    """Yield a transactional AsyncSession per request."""
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_ingestion_service(
    settings: Annotated["Settings", Depends(get_settings)],
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> IngestionService:
    """Construct an IngestionService backed by PostgreSQL."""
    return IngestionService(
        SqlAlchemyIngestionRepository(session),
        corpora_root=Path(settings.corpora_dir),
    )


def get_embedder(request: Request) -> Embedder:
    """Return configured dense Embedder instance from app state."""
    return cast("Embedder", request.app.state.embedder)


def get_sparse_embedder(request: Request) -> SparseEmbedder | None:
    """Return configured optional SparseEmbedder instance from app state."""
    return cast("SparseEmbedder | None", getattr(request.app.state, "sparse_embedder", None))


def get_reranker(request: Request) -> Reranker | None:
    """Return configured optional Reranker instance from app state."""
    return cast("Reranker | None", getattr(request.app.state, "reranker", None))


def get_vector_store(request: Request) -> VectorStore:
    """Return configured VectorStore instance from app state."""
    return cast("VectorStore", request.app.state.vector_store)


def get_retrieval_service(
    request: Request,
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> RetrievalService:
    """Construct a RetrievalService wired with Postgres index repo, dense, and hybrid."""
    settings = get_settings(request)
    embedder = get_embedder(request)
    sparse_embedder = get_sparse_embedder(request)
    reranker = get_reranker(request)
    vector_store = get_vector_store(request)
    dense_ret = DenseRetriever(embedder, vector_store, reranker=reranker)
    hybrid_ret = (
        HybridRetriever(embedder, sparse_embedder, vector_store, reranker=reranker)
        if sparse_embedder is not None
        else None
    )
    return RetrievalService(
        SqlAlchemyIndexRepository(session),
        dense_ret,
        hybrid_retriever=hybrid_ret,
        default_dense_model=settings.embedding_model,
    )


def get_indexing_service(
    request: Request,
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> IndexingService:
    """Construct an IndexingService wired with Postgres, Embedder, SparseEmbedder, VectorStore."""
    return IndexingService(
        SqlAlchemyIndexRepository(session),
        get_embedder(request),
        get_vector_store(request),
        sparse_embedder=get_sparse_embedder(request),
    )


class IngestionTaskContext:
    """Groups request-scoped ingestion service, session, and background runner deps."""

    def __init__(
        self,
        *,
        service: IngestionService,
        session: "AsyncSession",
        session_factory: "async_sessionmaker[AsyncSession]",
        corpora_root: Path,
        embedder: Embedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.service = service
        self.session = session
        self.session_factory = session_factory
        self.corpora_root = corpora_root
        self.embedder = embedder
        self.sparse_embedder = sparse_embedder
        self.vector_store = vector_store


def get_llm_client(request: Request) -> LLMClient:
    """Return configured LLMClient instance from app state."""
    return cast("LLMClient", request.app.state.llm_client)


def get_judge_llm_client(request: Request) -> LLMClient:
    """Return configured judge LLMClient instance from app state."""
    return cast("LLMClient", request.app.state.judge_client)


def get_eval_service(
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> EvalService:
    """Construct an EvalService backed by PostgreSQL."""
    return EvalService(SqlAlchemyEvalRepository(session))


class EvalTaskContext:
    """Groups request-scoped eval service, session, and background runner deps."""

    def __init__(
        self,
        *,
        service: EvalService,
        session: "AsyncSession",
        session_factory: "async_sessionmaker[AsyncSession]",
        settings: "Settings",
        embedder: Embedder,
        sparse_embedder: SparseEmbedder | None,
        reranker: Reranker | None,
        vector_store: VectorStore,
        llm_client: LLMClient,
        judge_client: LLMClient,
        run_tracer: RunTracer,
    ) -> None:
        self.service = service
        self.session = session
        self.session_factory = session_factory
        self.settings = settings
        self.embedder = embedder
        self.sparse_embedder = sparse_embedder
        self.reranker = reranker
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.judge_client = judge_client
        self.run_tracer = run_tracer


def get_eval_task_context(
    request: Request,
    service: Annotated[EvalService, Depends(get_eval_service)],
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> EvalTaskContext:
    """Bundle dependencies needed to enqueue and execute background evaluation runs."""
    return EvalTaskContext(
        service=service,
        session=session,
        session_factory=get_session_factory(request),
        settings=get_settings(request),
        embedder=get_embedder(request),
        sparse_embedder=get_sparse_embedder(request),
        reranker=get_reranker(request),
        vector_store=get_vector_store(request),
        llm_client=get_llm_client(request),
        judge_client=get_judge_llm_client(request),
        run_tracer=get_run_tracer(request),
    )


def get_run_tracer(request: Request) -> RunTracer:
    """Return configured RunTracer instance from app state."""
    return cast("RunTracer", getattr(request.app.state, "run_tracer", NoopTracer()))


def build_default_tool_registry(session: "AsyncSession") -> ToolRegistry:
    """Build the default bounded ToolRegistry for the request session."""
    return ToolRegistry(
        [
            CalculatorTool(),
            DocLookupTool(PostgresDocLookupProvider(session)),
            CreateTicketTool(),
        ]
    )


def get_query_service(
    request: Request,
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> QueryService:
    """Construct a QueryService wired with Postgres repos, retrievers, tools, and LLMClient."""
    settings = get_settings(request)
    embedder = get_embedder(request)
    sparse_embedder = get_sparse_embedder(request)
    reranker = get_reranker(request)
    vector_store = get_vector_store(request)
    dense_ret = DenseRetriever(embedder, vector_store, reranker=reranker)
    hybrid_ret = (
        HybridRetriever(embedder, sparse_embedder, vector_store, reranker=reranker)
        if sparse_embedder is not None
        else None
    )
    return QueryService(
        agent_repo=SqlAlchemyAgentRepository(session),
        index_repo=SqlAlchemyIndexRepository(session),
        llm=get_llm_client(request),
        dense_retriever=dense_ret,
        hybrid_retriever=hybrid_ret,
        default_dense_model=settings.embedding_model,
        llm_model=settings.llm_model,
        tools=build_default_tool_registry(session),
        tracer=get_run_tracer(request),
        entailment_check=settings.citation_entailment_check,
        verifier_llm=(
            get_judge_llm_client(request) if settings.citation_entailment_check else None
        ),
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


def get_approval_service(
    request: Request,
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> ApprovalService:
    """Construct an ApprovalService for resuming or rejecting pending tool calls."""
    settings = get_settings(request)
    dense_ret = DenseRetriever(
        get_embedder(request),
        get_vector_store(request),
        reranker=get_reranker(request),
    )
    return ApprovalService(
        agent_repo=SqlAlchemyAgentRepository(session),
        llm=get_llm_client(request),
        retriever=dense_ret,
        tools=build_default_tool_registry(session),
        llm_model=settings.llm_model,
        tracer=get_run_tracer(request),
        entailment_check=settings.citation_entailment_check,
        verifier_llm=(
            get_judge_llm_client(request) if settings.citation_entailment_check else None
        ),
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


def get_ingestion_task_context(
    request: Request,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    session: Annotated["AsyncSession", Depends(get_db_session)],
) -> IngestionTaskContext:
    """Bundle dependencies needed to enqueue and schedule background ingestion."""
    settings = get_settings(request)
    return IngestionTaskContext(
        service=service,
        session=session,
        session_factory=get_session_factory(request),
        corpora_root=Path(settings.corpora_dir),
        embedder=get_embedder(request),
        sparse_embedder=get_sparse_embedder(request),
        vector_store=get_vector_store(request),
    )
