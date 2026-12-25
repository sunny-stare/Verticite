"""FastAPI application factory, lifespan wiring, and request middleware."""

from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, Response
from qdrant_client import AsyncQdrantClient

from groundrag.api.auth import parse_api_keys
from groundrag.api.demo_guard import PostgresRateLimiter, SlidingWindowRateLimiter
from groundrag.api.deps import PostgresReadinessProbe, QdrantReadinessProbe
from groundrag.api.errors import register_exception_handlers
from groundrag.api.v1 import v1_router
from groundrag.config import Environment, LLMProvider, Settings, TracingBackend
from groundrag.db.session import create_engine, create_session_factory
from groundrag.embeddings.base import Embedder, FakeEmbedder, FakeSparseEmbedder, SparseEmbedder
from groundrag.embeddings.sparse import FastEmbedSparseEmbedder
from groundrag.embeddings.st_embedder import SentenceTransformerEmbedder
from groundrag.errors import ConfigError
from groundrag.llm.factory import build_llm_client, parse_extra_body_json
from groundrag.llm.fake import FakeLLM
from groundrag.llm.pricing import has_known_pricing, parse_pricing_overrides
from groundrag.logging import bind_log_context, clear_log_context, configure_logging, get_logger
from groundrag.retrieval.qdrant_store import QdrantVectorStore
from groundrag.retrieval.rerank import CrossEncoderReranker, FakeReranker, Reranker
from groundrag.tracing.base import NoopTracer, RunTracer
from groundrag.tracing.langfuse_tracer import LangfuseTracer

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from pydantic import SecretStr

    from groundrag.llm.base import LLMClient

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_log = get_logger(__name__)


def _resolve_request_id(raw: str | None) -> str:
    if raw is not None and _REQUEST_ID_PATTERN.fullmatch(raw):
        return raw
    return str(uuid4())


def _build_run_tracer(settings: Settings) -> RunTracer:
    if settings.tracing_backend == TracingBackend.LANGFUSE:
        return LangfuseTracer(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url,
        )
    return NoopTracer()


def _build_configured_llm(
    provider: LLMProvider,
    *,
    base_url: str,
    api_key: SecretStr,
    model: str,
    fallback_name: str,
    allow_unconfigured_fake: bool,
    max_attempts: int = 3,
    extra_body: dict[str, object] | None = None,
) -> LLMClient:
    if provider == LLMProvider.FAKE or (
        allow_unconfigured_fake and not api_key.get_secret_value() and not base_url
    ):
        return FakeLLM(model_name=model or fallback_name)
    return build_llm_client(
        provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_attempts=max_attempts,
        extra_body=extra_body,
    )


def _build_lifespan(  # noqa: PLR0915
    settings: Settings,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings.database_url)
        session_factory = create_session_factory(engine)
        qdrant_http = httpx.AsyncClient(
            base_url=settings.qdrant_url,
            timeout=settings.health_check_timeout_s,
        )
        qdrant_client = AsyncQdrantClient(
            url=settings.qdrant_url,
            timeout=int(max(1.0, settings.health_check_timeout_s)),
            check_compatibility=False,
        )
        embedder: Embedder = (
            FakeEmbedder()
            if settings.embedding_model == "fake"
            else SentenceTransformerEmbedder(settings.embedding_model)
        )
        sparse_embedder: SparseEmbedder | None
        if not settings.sparse_embedding_model:
            sparse_embedder = None
        elif settings.embedding_model == "fake" or settings.sparse_embedding_model == "fake":
            sparse_embedder = FakeSparseEmbedder()
        else:
            sparse_embedder = FastEmbedSparseEmbedder(settings.sparse_embedding_model)

        reranker: Reranker | None = None
        if settings.reranker_enabled:
            reranker = (
                FakeReranker()
                if settings.embedding_model == "fake" or settings.reranker_model == "fake"
                else CrossEncoderReranker(settings.reranker_model)
            )

        llm_client = _build_configured_llm(
            settings.llm_provider,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            fallback_name="fake-llm",
            allow_unconfigured_fake=settings.environment == Environment.TEST,
            max_attempts=settings.llm_http_max_attempts,
            extra_body=parse_extra_body_json(settings.llm_extra_body_json),
        )
        judge_client = _build_configured_llm(
            settings.judge_provider,
            base_url=settings.judge_base_url,
            api_key=settings.judge_api_key,
            model=settings.judge_model,
            fallback_name="fake-judge",
            allow_unconfigured_fake=True,
            max_attempts=settings.llm_http_max_attempts,
        )

        run_tracer = _build_run_tracer(settings)

        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.qdrant_http = qdrant_http
        app.state.qdrant_client = qdrant_client
        app.state.embedder = embedder
        app.state.sparse_embedder = sparse_embedder
        app.state.reranker = reranker
        app.state.llm_client = llm_client
        app.state.judge_client = judge_client
        app.state.run_tracer = run_tracer
        app.state.vector_store = QdrantVectorStore(qdrant_client)
        app.state.postgres_probe = PostgresReadinessProbe(
            engine,
            timeout_s=settings.health_check_timeout_s,
        )
        app.state.qdrant_probe = QdrantReadinessProbe(
            qdrant_http,
            timeout_s=settings.health_check_timeout_s,
        )
        if settings.environment in {Environment.PROD, Environment.DEMO}:
            app.state.rate_limiter = PostgresRateLimiter(
                engine,
                max_requests=settings.query_rate_limit_per_minute,
            )
        try:
            yield
        finally:
            tracer_close = getattr(run_tracer, "aclose", None)
            if callable(tracer_close):
                await tracer_close()
            aclose = getattr(llm_client, "aclose", None)
            if callable(aclose):
                await aclose()
            judge_close = getattr(judge_client, "aclose", None)
            if callable(judge_close):
                await judge_close()
            await qdrant_client.close()
            await qdrant_http.aclose()
            await engine.dispose()

    return lifespan


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved = settings or Settings()
    configure_logging(log_level=resolved.log_level, environment=resolved.environment)

    app = FastAPI(
        title="GroundRAG API",
        version=resolved.app_version,
        lifespan=_build_lifespan(resolved),
    )
    app.state.settings = resolved
    if resolved.auth_required:
        api_keys = parse_api_keys(resolved.api_keys_json)
        if not api_keys:
            raise ConfigError("AUTH_REQUIRED=true requires non-empty API_KEYS_JSON.")
        app.state.api_keys = api_keys
    else:
        app.state.api_keys = {}
    if resolved.environment in {Environment.PROD, Environment.DEMO}:
        extra_pricing = parse_pricing_overrides(resolved.model_pricing_json)
        if (
            resolved.llm_provider != LLMProvider.FAKE
            and resolved.llm_model
            and not has_known_pricing(
                resolved.llm_model,
                base_url=resolved.llm_base_url,
                extra_pricing=extra_pricing,
            )
        ):
            _log.warning("prod_llm_missing_explicit_pricing", model=resolved.llm_model)
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved.query_rate_limit_per_minute
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        bind_log_context(request_id=request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            latency_ms = int((time.perf_counter() - started) * 1000)
            _log.info(
                "http_request",
                method=request.method,
                path=request.url.path,
                latency_ms=latency_ms,
            )
            clear_log_context()
        response.headers["X-Request-ID"] = request_id
        return response

    register_exception_handlers(app)
    app.include_router(v1_router, prefix="/api/v1")
    return app
