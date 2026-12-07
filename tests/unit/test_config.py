"""Unit tests for Settings validation and env loading."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from groundrag.config import Environment, LLMProvider, Settings, TracingBackend


def test_settings_defaults_without_env_file() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "groundrag"
    assert settings.environment == Environment.LOCAL
    assert settings.log_level == "INFO"
    assert settings.llm_provider == LLMProvider.ANTHROPIC
    assert settings.tracing_backend == TracingBackend.DB
    assert settings.query_daily_budget_usd == 2.0


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "ci")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example.com/")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@db.internal:5432/rag")

    settings = Settings(_env_file=None)
    assert settings.environment == Environment.CI
    assert settings.log_level == "DEBUG"
    assert settings.llm_provider == LLMProvider.FAKE
    assert settings.qdrant_url == "https://qdrant.example.com"
    assert "sk-secret-value" not in repr(settings)
    assert "sk-secret-value" not in str(settings)
    assert settings.llm_api_key.get_secret_value() == "sk-secret-value"


def test_settings_is_frozen() -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(ValidationError):
        settings.log_level = "DEBUG"  # type: ignore[misc]  # verify frozen model immutability


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("database_url", "sqlite:///local.db"),
        ("database_url", "postgresql://user:pass@localhost:5432/app"),
        ("database_url", "postgresql+asyncpg:///nohost"),
        ("qdrant_url", "ftp://qdrant:6333"),
        ("qdrant_url", "http://"),
        ("log_level", "TRACE"),
        ("environment", "staging"),
        ("llm_provider", "unknown"),
        ("query_daily_budget_usd", -0.01),
        ("health_check_timeout_s", 0.0),
        ("health_check_timeout_s", 31.0),
    ],
)
def test_settings_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({field: value})
