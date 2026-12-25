"""Domain exceptions decoupled from HTTP transport."""

from __future__ import annotations


class GroundRAGError(Exception):
    """Base class for all domain errors in GroundRAG."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "internal_error",
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.detail = detail or message


class ConfigError(GroundRAGError):
    """Raised when configuration is invalid or incomplete."""

    def __init__(self, message: str, *, code: str = "config_error") -> None:
        super().__init__(message, code=code)


class NotFoundError(GroundRAGError):
    """Raised when a requested domain entity does not exist."""

    def __init__(self, message: str, *, code: str = "not_found") -> None:
        super().__init__(message, code=code)


class ConflictError(GroundRAGError):
    """Raised on state conflict or uniqueness violation."""

    def __init__(self, message: str, *, code: str = "conflict") -> None:
        super().__init__(message, code=code)


class DomainValidationError(GroundRAGError):
    """Raised when domain-level validation rejects an input."""

    def __init__(self, message: str, *, code: str = "validation_error") -> None:
        super().__init__(message, code=code)


class RateLimitError(GroundRAGError):
    """Raised when rate limit or daily budget cap is exceeded."""

    def __init__(self, message: str, *, code: str = "rate_limit_exceeded") -> None:
        super().__init__(message, code=code)


class UnauthorizedError(GroundRAGError):
    """Raised when authentication credentials are missing or invalid."""

    def __init__(self, message: str, *, code: str = "unauthorized") -> None:
        super().__init__(message, code=code)


class ForbiddenError(GroundRAGError):
    """Raised when an operation is forbidden (e.g. DEMO_READ_ONLY mode)."""

    def __init__(self, message: str, *, code: str = "forbidden") -> None:
        super().__init__(message, code=code)


class DependencyUnavailableError(GroundRAGError):
    """Raised when a required backing service (Postgres, Qdrant, etc.) is down."""

    def __init__(
        self,
        dependency: str,
        message: str | None = None,
        *,
        code: str = "dependency_unavailable",
    ) -> None:
        resolved = message or f"Required dependency '{dependency}' is unavailable."
        super().__init__(resolved, code=code)
        self.dependency = dependency


class ExternalServiceError(GroundRAGError):
    """Raised when an upstream provider call fails unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "external_service_error",
        retryable: bool = True,
    ) -> None:
        super().__init__(message, code=code)
        self.retryable = retryable
