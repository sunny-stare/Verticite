"""Anthropic Messages API client implementing `LLMClient`."""

from __future__ import annotations

from typing import TypeVar

import httpx
from pydantic import BaseModel, SecretStr
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from groundrag.errors import ConfigError, ExternalServiceError
from groundrag.llm.base import LLMParams, LLMResult
from groundrag.llm.pricing import MODEL_PRICING_USD_PER_M, estimate_cost_usd
from groundrag.logging import get_logger

T = TypeVar("T", bound=BaseModel)

_log = get_logger(__name__)
_DEFAULT_ANTHROPIC_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"
_HTTP_RETRY_STATUSES = {429, 500, 502, 503, 504}

# Prices in USD per 1M tokens: (input_usd, output_usd) — recorded in ADR-002.
ANTHROPIC_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    k: v for k, v in MODEL_PRICING_USD_PER_M.items() if k.startswith("claude-")
}


class _RetryableHTTPError(Exception):
    """Internal marker for transient Anthropic HTTP errors."""


def estimate_anthropic_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost with conservative fallback for unknown Anthropic models."""
    return estimate_cost_usd(model, input_tokens, output_tokens)


class AnthropicLLMClient:
    """Anthropic `/v1/messages` client using tool-choice structured output."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        model: str,
        base_url: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.get_secret_value().strip():
            raise ConfigError("Anthropic API key is required when llm_provider='anthropic'")
        if not model.strip():
            raise ConfigError("llm_model is required when llm_provider='anthropic'")
        self._api_key = api_key
        self._model = model
        self._base_url = (base_url or _DEFAULT_ANTHROPIC_URL).rstrip("/")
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
        """Generate structured JSON via Anthropic tool calling and validate against `schema`."""
        resolved_model = params.model or self._model
        body: dict[str, object] = {
            "model": resolved_model,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "tools": [
                {
                    "name": "structured_output",
                    "description": f"Return structured response matching {schema.__name__}.",
                    "input_schema": schema.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": "structured_output"},
        }
        headers = {
            "x-api-key": self._api_key.get_secret_value(),
            "anthropic-version": _ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        raw = await self._post_with_retry(body=body, headers=headers, timeout_s=params.timeout_s)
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
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
                reraise=True,
            ):
                with attempt:
                    return await self._post_once(body=body, headers=headers, timeout_s=timeout_s)
        except _RetryableHTTPError as exc:
            raise ExternalServiceError(
                f"Anthropic API failed after 3 attempt(s): {exc}",
                retryable=False,
            ) from exc
        raise ExternalServiceError("Anthropic retry loop exited unexpectedly")

    async def _post_once(
        self,
        *,
        body: dict[str, object],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, object]:
        try:
            response = await self._client.post(
                "/v1/messages",
                json=body,
                headers=headers,
                timeout=timeout_s,
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            _log.warning("anthropic_request_transient_error", error_type=type(exc).__name__)
            raise _RetryableHTTPError(str(exc)) from exc

        if response.status_code in _HTTP_RETRY_STATUSES:
            _log.warning("anthropic_http_retryable_status", status_code=response.status_code)
            raise _RetryableHTTPError(f"HTTP {response.status_code}")
        if response.status_code >= httpx.codes.BAD_REQUEST:
            _log.warning("anthropic_http_error", status_code=response.status_code)
            raise ExternalServiceError(
                f"Anthropic API returned HTTP {response.status_code}",
                retryable=response.status_code >= httpx.codes.INTERNAL_SERVER_ERROR,
            )

        data = response.json()
        if not isinstance(data, dict):
            raise ExternalServiceError("Anthropic API returned non-object JSON payload")
        return {str(k): v for k, v in data.items()}

    def _parse_response(
        self,
        *,
        raw: dict[str, object],
        schema: type[T],
        model: str,
    ) -> LLMResult[T]:
        content = raw.get("content")
        tool_input: object = None
        if isinstance(content, list):
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and block.get("name") == "structured_output"
                ):
                    tool_input = block.get("input")
                    break
        if not isinstance(tool_input, dict):
            raise ExternalServiceError("Anthropic response missing structured_output tool_use")

        parsed = schema.model_validate(tool_input)
        usage = raw.get("usage")
        in_tok = int(usage.get("input_tokens") or 0) if isinstance(usage, dict) else 0
        out_tok = int(usage.get("output_tokens") or 0) if isinstance(usage, dict) else 0
        return LLMResult(
            parsed=parsed,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_anthropic_cost_usd(model, in_tok, out_tok),
        )
