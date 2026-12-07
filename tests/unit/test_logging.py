"""Unit tests for structured logging and secret redaction."""

from __future__ import annotations

import io
import json
import logging

from groundrag.config import Environment
from groundrag.logging import (
    REDACTED,
    bind_log_context,
    clear_log_context,
    configure_logging,
    get_logger,
    redact_sensitive_fields,
)


def test_redact_sensitive_fields_masks_secrets_and_keeps_token_counts() -> None:
    event: dict[str, object] = {
        "event": "llm_call",
        "authorization": "Bearer super-secret-jwt",
        "llm_api_key": "sk-ant-1234567890abcdef",
        "headers": {"X-Api-Key": "secret-key", "Content-Type": "application/json"},
        "nested": [{"password": "pw", "note": "Bearer another-secret-token"}],
        "dsn": "postgresql+asyncpg://app:secretpass@db:5432/app",
        "input_tokens": 120,
        "output_tokens": 45,
    }

    result = redact_sensitive_fields(None, "info", event)
    assert result["authorization"] == REDACTED
    assert result["llm_api_key"] == REDACTED
    assert result["headers"] == {"X-Api-Key": REDACTED, "Content-Type": "application/json"}
    assert result["nested"] == [{"password": REDACTED, "note": f"Bearer {REDACTED}"}]
    assert result["dsn"] == f"postgresql+asyncpg://app:{REDACTED}@db:5432/app"
    assert result["input_tokens"] == 120
    assert result["output_tokens"] == 45


def test_configure_logging_emits_json_with_bound_context() -> None:
    configure_logging(log_level="INFO", environment=Environment.CI)
    stream = io.StringIO()
    handler = logging.getLogger().handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    original_stream = handler.stream
    handler.setStream(stream)
    try:
        bind_log_context(request_id="req-123", api_key="sk-should-redact")
        get_logger("test.logger").info("hello", Authorization="Bearer abc.def.ghi")
    finally:
        clear_log_context()
        handler.setStream(original_stream)

    payload = json.loads(stream.getvalue().strip())
    assert payload["event"] == "hello"
    assert payload["request_id"] == "req-123"
    assert payload["api_key"] == REDACTED
    assert payload["Authorization"] == REDACTED
