"""RFC 9457 application/problem+json error schemas and FastAPI handlers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from groundrag.errors import (
    ConfigError,
    ConflictError,
    DependencyUnavailableError,
    DomainValidationError,
    ExternalServiceError,
    ForbiddenError,
    GroundRAGError,
    NotFoundError,
    RateLimitError,
    UnauthorizedError,
)
from groundrag.logging import get_logger

if TYPE_CHECKING:
    from fastapi import FastAPI

PROBLEM_MEDIA_TYPE = "application/problem+json"
ERROR_TYPE_BASE = "https://groundrag.local/errors"

_log = get_logger(__name__)

_DOMAIN_ERROR_MAP: dict[type[GroundRAGError], tuple[int, str, str]] = {
    DomainValidationError: (
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "Validation Error",
        "validation-error",
    ),
    NotFoundError: (status.HTTP_404_NOT_FOUND, "Not Found", "not-found"),
    ConflictError: (status.HTTP_409_CONFLICT, "Conflict", "conflict"),
    UnauthorizedError: (status.HTTP_401_UNAUTHORIZED, "Unauthorized", "unauthorized"),
    ForbiddenError: (status.HTTP_403_FORBIDDEN, "Forbidden", "forbidden"),
    RateLimitError: (
        status.HTTP_429_TOO_MANY_REQUESTS,
        "Too Many Requests",
        "rate-limit-exceeded",
    ),
    DependencyUnavailableError: (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Service Unavailable",
        "dependency-unavailable",
    ),
    ExternalServiceError: (
        status.HTTP_502_BAD_GATEWAY,
        "Bad Gateway",
        "external-service-error",
    ),
    ConfigError: (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Configuration Error",
        "config-error",
    ),
}


class ProblemDetail(BaseModel):
    """RFC 9457 Problem Details payload."""

    model_config = ConfigDict(frozen=True)

    type: str
    title: str
    status: int
    detail: str
    instance: str | None = None
    code: str | None = None
    request_id: str | None = None


def resolve_domain_error(exc: GroundRAGError) -> tuple[int, str, str]:
    """Resolve HTTP status, title, and type slug for a domain exception."""
    for exc_type, mapping in _DOMAIN_ERROR_MAP.items():
        if isinstance(exc, exc_type):
            return mapping
    return (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Internal Server Error",
        "internal-error",
    )


def _request_id_from(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def _problem_response(
    request: Request,
    *,
    status_code: int,
    title: str,
    detail: str,
    slug: str,
    code: str | None = None,
) -> JSONResponse:
    request_id = _request_id_from(request)
    payload = ProblemDetail(
        type=f"{ERROR_TYPE_BASE}/{slug}",
        title=title,
        status=status_code,
        detail=detail,
        instance=request.url.path,
        code=code,
        request_id=request_id,
    )
    headers = {"X-Request-ID": request_id} if request_id else {}
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(exclude_none=True),
        media_type=PROBLEM_MEDIA_TYPE,
        headers=headers,
    )


async def _handle_domain_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, GroundRAGError):
        raise exc
    http_status, title, slug = resolve_domain_error(exc)
    _log.warning(
        "domain_error",
        code=exc.code,
        status_code=http_status,
        path=request.url.path,
    )
    return _problem_response(
        request,
        status_code=http_status,
        title=title,
        detail=exc.detail,
        slug=slug,
        code=exc.code,
    )


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        raise exc
    error_count = len(exc.errors())
    _log.warning("request_validation_failed", error_count=error_count, path=request.url.path)
    return _problem_response(
        request,
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        title="Request Validation Error",
        detail=f"Request validation failed with {error_count} error(s).",
        slug="request-validation-error",
        code="request_validation_error",
    )


async def _handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    detail = exc.detail if isinstance(exc.detail, str) else "HTTP error occurred."
    return _problem_response(
        request,
        status_code=exc.status_code,
        title="HTTP Error",
        detail=detail,
        slug="http-error",
        code=f"http_{exc.status_code}",
    )


async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    _log.error(
        "unhandled_exception",
        error_type=type(exc).__name__,
        path=request.url.path,
    )
    return _problem_response(
        request,
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        title="Internal Server Error",
        detail="An unexpected internal error occurred.",
        slug="internal-error",
        code="internal_error",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach RFC 9457 problem+json exception handlers to the FastAPI app."""
    app.add_exception_handler(GroundRAGError, _handle_domain_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected_error)
