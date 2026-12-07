"""Structured logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import re
import sys
from typing import TYPE_CHECKING, cast

import structlog

from groundrag.config import Environment

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping
    from typing import TextIO

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api_key",
        "apikey",
        "llm_api_key",
        "judge_api_key",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "access_token",
        "refresh_token",
        "auth_token",
        "bearer_token",
        "cookie",
        "set-cookie",
        "database_url",
    }
)

_SENSITIVE_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9\-_]{10,}\b"),
    re.compile(r"(?i)(postgresql(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)"),
)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if normalized in _SENSITIVE_KEY_EXACT:
        return True
    return normalized.endswith(("_api_key", "_secret", "_password", "_passwd"))


def _scrub_string(value: str) -> str:
    scrubbed = value
    for idx, pattern in enumerate(_SENSITIVE_VALUE_PATTERNS):
        if idx == 0:
            scrubbed = pattern.sub(f"Bearer {REDACTED}", scrubbed)
        elif idx == 1:
            scrubbed = pattern.sub(REDACTED, scrubbed)
        else:
            scrubbed = pattern.sub(rf"\1{REDACTED}\3", scrubbed)
    return scrubbed


def _redact_value(value: object) -> object:
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, dict):
        return {
            k: (REDACTED if isinstance(k, str) and _is_sensitive_key(k) else _redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


def redact_sensitive_fields(
    _logger: object,
    _method_name: str,
    event_dict: MutableMapping[str, object],
) -> MutableMapping[str, object]:
    """Structlog processor that redacts keys, credentials, and Authorization headers."""
    for key in list(event_dict.keys()):
        if _is_sensitive_key(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _redact_value(event_dict[key])
    return event_dict


def _build_shared_processors() -> list[structlog.types.Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        redact_sensitive_fields,
    ]


def configure_logging(
    *,
    log_level: str = "INFO",
    environment: Environment = Environment.LOCAL,
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and stdlib logging."""
    shared_processors = _build_shared_processors()
    target_stream = stream if stream is not None else sys.stdout
    use_console = environment == Environment.LOCAL and sys.stderr.isatty()
    renderer: structlog.types.Processor = (
        structlog.dev.ConsoleRenderer() if use_console else structlog.processors.JSONRenderer()
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(target_stream)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a typed structlog logger."""
    return cast("structlog.stdlib.BoundLogger", structlog.get_logger(name))


def bind_log_context(**values: object) -> None:
    """Bind context variables (such as request_id) to the current async context."""
    sanitized: Mapping[str, object] = {
        k: (REDACTED if _is_sensitive_key(k) else _redact_value(v)) for k, v in values.items()
    }
    structlog.contextvars.bind_contextvars(**sanitized)


def clear_log_context() -> None:
    """Clear bound context variables."""
    structlog.contextvars.clear_contextvars()
