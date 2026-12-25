"""Application configuration loaded exclusively from environment variables."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from groundrag import __version__


class Environment(StrEnum):
    """Runtime environment identifiers."""

    LOCAL = "local"
    CI = "ci"
    TEST = "test"
    DEMO = "demo"
    PROD = "prod"


class LLMProvider(StrEnum):
    """Supported LLM backend providers."""

    ANTHROPIC = "anthropic"
    OPENAI_COMPAT = "openai_compat"
    FAKE = "fake"


class TracingBackend(StrEnum):
    """Supported observability tracing backends."""

    DB = "db"
    LANGFUSE = "langfuse"


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Immutable 12-factor application settings.

    Only this module reads environment variables or `.env` files.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    app_name: str = "groundrag"
    app_version: str = __version__
    environment: Environment = Environment.LOCAL
    log_level: LogLevel = "INFO"

    database_url: str = "postgresql+asyncpg://app:app@localhost:5432/app"
    qdrant_url: str = "http://localhost:6333"

    llm_provider: LLMProvider = LLMProvider.ANTHROPIC
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    llm_max_tokens: int = Field(default=1024, gt=0, le=32768)
    llm_timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_http_max_attempts: int = Field(default=3, ge=1, le=10)
    llm_extra_body_json: str = ""

    judge_provider: LLMProvider = LLMProvider.OPENAI_COMPAT
    judge_base_url: str = ""
    judge_api_key: SecretStr = SecretStr("")
    judge_model: str = ""
    verifier_max_tokens: int = Field(default=1024, gt=0, le=8192)

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"
    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-base"
    corpora_dir: str = "corpora"
    tracing_backend: TracingBackend = TracingBackend.DB
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    demo_read_only: bool = False
    query_daily_budget_usd: float = Field(default=2.0, ge=0.0)
    query_rate_limit_per_minute: int = Field(default=30, ge=0)
    query_max_length: int = Field(default=2000, ge=1, le=10000)
    query_max_top_k: int = Field(default=20, ge=1, le=50)
    model_pricing_json: str = ""
    auth_required: bool = False
    api_keys_json: str = ""
    trusted_proxy_cidrs: str = ""
    redis_url: str = ""
    ingest_execution_mode: Literal["in_process", "worker"] = "in_process"
    citation_entailment_check: bool = False
    health_check_timeout_s: float = Field(default=2.0, gt=0.0, le=30.0)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "postgresql+asyncpg" or not parsed.hostname:
            msg = "database_url must use the 'postgresql+asyncpg://' scheme with a host"
            raise ValueError(msg)
        return value

    @field_validator("qdrant_url")
    @classmethod
    def _validate_qdrant_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            msg = "qdrant_url must use http:// or https:// with a host"
            raise ValueError(msg)
        return value.rstrip("/")
