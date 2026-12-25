"""OpenAI-compatible `/chat/completions` client implementing `LLMClient`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx
from pydantic import BaseModel, SecretStr
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt

from groundrag.errors import ConfigError, ExternalServiceError
from groundrag.llm.base import LLMParams, LLMResult
from groundrag.llm.pricing import MODEL_PRICING_USD_PER_M, estimate_cost_usd
from groundrag.llm.structured import validate_json_schema
from groundrag.logging import get_logger

T = TypeVar("T", bound=BaseModel)

_log = get_logger(__name__)
_HTTP_RETRY_STATUSES = {429, 500, 502, 503, 504}

OPENAI_COMPAT_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    k: v for k, v in MODEL_PRICING_USD_PER_M.items() if k.startswith("gpt-")
}


class _RetryableHTTPError(Exception):
    """Internal marker for transient OpenAI-compatible HTTP errors."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    stripped = header_val.strip()
    try:
        return float(stripped)
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return max(0.0, (parsed - datetime.now(tz=UTC)).total_seconds())


def _wait_with_retry_after(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, _RetryableHTTPError) and exc.retry_after is not None:
        return min(max(exc.retry_after, 0.5), 30.0)
    exp: float = 1.0 * (2 ** max(0, retry_state.attempt_number - 1))
    return min(exp, 10.0)


def estimate_openai_compat_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    base_url: str = "",
) -> float:
    """Compute estimated USD cost; 0.0 only for local endpoints, conservative fallback otherwise."""
    return estimate_cost_usd(model, input_tokens, output_tokens, base_url=base_url)


class OpenAICompatLLMClient:
    """OpenAI-compatible chat completions client (Ollama, OpenAI, Groq, vLLM)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr,
        model: str,
        http_client: httpx.AsyncClient | None = None,
        max_attempts: int = 3,
        max_retry_after_s: float = 60.0,
        min_max_tokens: int | None = None,
        max_timeout_s: float | None = None,
        extra_body: dict[str, object] | None = None,
    ) -> None:
        if not base_url.strip():
            raise ConfigError("base_url is required for OpenAICompatLLMClient")
        if not model.strip():
            raise ConfigError("model is required for OpenAICompatLLMClient")
        if max_attempts < 1:
            raise ConfigError("max_attempts must be >= 1 for OpenAICompatLLMClient")
        if max_retry_after_s < 0:
            raise ConfigError("max_retry_after_s must be >= 0 for OpenAICompatLLMClient")
        self._base_url = base_url.rstrip("/") + "/"
        self._api_key = api_key
        self._model = model
        self._max_attempts = max_attempts
        self._max_retry_after_s = max_retry_after_s
        self._min_max_tokens = min_max_tokens
        self._max_timeout_s = max_timeout_s
        self._extra_body = dict(extra_body) if extra_body else {}
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(base_url=self._base_url)

    async def aclose(self) -> None:
        """Close the owned HTTP client."""
        if self._owns_client:
            await self._client.aclose()

    async def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        params: LLMParams,
    ) -> LLMResult[T]:
        """Generate structured JSON via `/chat/completions` and validate against `schema`."""
        resolved_model = params.model or self._model
        schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        augmented_system = (
            f"{system}\n\nReturn a single JSON object conforming strictly to this JSON Schema:\n"
            f"{schema_json}"
        )
        effective_max_tokens = (
            max(params.max_tokens, self._min_max_tokens)
            if self._min_max_tokens is not None
            else params.max_tokens
        )
        effective_timeout = (
            min(params.timeout_s, self._max_timeout_s)
            if self._max_timeout_s is not None
            else params.timeout_s
        )
        body: dict[str, object] = {
            "model": resolved_model,
            "temperature": params.temperature,
            "max_tokens": effective_max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": augmented_system},
                {"role": "user", "content": user},
            ],
        }
        if self._extra_body:
            body.update(self._extra_body)
        headers: dict[str, str] = {"content-type": "application/json"}
        secret = self._api_key.get_secret_value().strip()
        if secret:
            headers["authorization"] = f"Bearer {secret}"

        raw = await self._post_with_retry(body=body, headers=headers, timeout_s=effective_timeout)
        return self._parse_response(raw=raw, schema=schema, model=resolved_model)

    async def _post_with_retry(
        self,
        *,
        body: dict[str, object],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, object]:
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception_type(_RetryableHTTPError),
                stop=stop_after_attempt(self._max_attempts),
                wait=_wait_with_retry_after,
                reraise=True,
            ):
                with attempt:
                    return await self._post_once(body=body, headers=headers, timeout_s=timeout_s)
        except _RetryableHTTPError as exc:
            raise ExternalServiceError(
                f"OpenAI-compat API failed after {self._max_attempts} attempt(s): {exc}",
                retryable=False,
            ) from exc
        raise ExternalServiceError("OpenAI-compat retry loop exited unexpectedly")

    async def _post_once(
        self,
        *,
        body: dict[str, object],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, object]:
        try:
            response = await self._client.post(
                "chat/completions",
                json=body,
                headers=headers,
                timeout=timeout_s,
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            _log.warning("openai_compat_transient_error", error_type=type(exc).__name__)
            raise _RetryableHTTPError(str(exc)) from exc

        if response.status_code in _HTTP_RETRY_STATUSES:
            retry_after = _parse_retry_after(response.headers.get("retry-after"))
            _log.warning(
                "openai_compat_retryable_status",
                status_code=response.status_code,
                retry_after=retry_after,
            )
            if (
                response.status_code == httpx.codes.TOO_MANY_REQUESTS
                and retry_after is not None
                and retry_after > self._max_retry_after_s
            ):
                raise ExternalServiceError(
                    f"OpenAI-compat quota exhausted (HTTP 429, retry_after={retry_after:.1f}s)",
                    retryable=False,
                )
            raise _RetryableHTTPError(f"HTTP {response.status_code}", retry_after=retry_after)
        if response.status_code >= httpx.codes.BAD_REQUEST:
            _log.warning("openai_compat_http_error", status_code=response.status_code)
            raise ExternalServiceError(
                f"OpenAI-compat API returned HTTP {response.status_code}",
                retryable=response.status_code >= httpx.codes.INTERNAL_SERVER_ERROR,
            )

        data = response.json()
        if not isinstance(data, dict):
            raise ExternalServiceError("OpenAI-compat API returned non-object JSON payload")
        return {str(k): v for k, v in data.items()}

    def _parse_response(
        self,
        *,
        raw: dict[str, object],
        schema: type[T],
        model: str,
    ) -> LLMResult[T]:
        choices = raw.get("choices")
        content_text: str | None = None
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    content_text = str(message["content"])
        if content_text is None:
            raise ExternalServiceError("OpenAI-compat response missing choices[0].message.content")

        parsed = validate_json_schema(content_text, schema)
        usage = raw.get("usage")
        in_tok = int(usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
        out_tok = int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0
        return LLMResult(
            parsed=parsed,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_openai_compat_cost_usd(
                model, in_tok, out_tok, base_url=self._base_url
            ),
        )
