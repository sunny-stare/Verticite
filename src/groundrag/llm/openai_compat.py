"""OpenAI-compatible `/chat/completions` client implementing `LLMClient`."""

from __future__ import annotations

import json
from typing import TypeVar

import httpx
from pydantic import BaseModel, SecretStr
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from groundrag.errors import ConfigError, ExternalServiceError
from groundrag.llm.base import LLMParams, LLMResult
from groundrag.llm.structured import validate_json_schema
from groundrag.logging import get_logger

T = TypeVar("T", bound=BaseModel)

_log = get_logger(__name__)
_HTTP_RETRY_STATUSES = {429, 500, 502, 503, 504}
_TOKENS_PER_MILLION = 1_000_000.0

# Optional hosted OpenAI-compatible pricing in USD per 1M tokens (local Ollama = 0.0).
OPENAI_COMPAT_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class _RetryableHTTPError(Exception):
    """Internal marker for transient OpenAI-compatible HTTP errors."""


def estimate_openai_compat_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost for known hosted models; 0.0 for local models."""
    prices = OPENAI_COMPAT_PRICING_USD_PER_M.get(model)
    if prices is None:
        return 0.0
    in_price, out_price = prices
    return (input_tokens * in_price + output_tokens * out_price) / _TOKENS_PER_MILLION


class OpenAICompatLLMClient:
    """OpenAI-compatible chat completions client (Ollama, OpenAI, Groq, vLLM)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr,
        model: str,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url.strip():
            raise ConfigError("base_url is required for OpenAICompatLLMClient")
        if not model.strip():
            raise ConfigError("model is required for OpenAICompatLLMClient")
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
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
        body: dict[str, object] = {
            "model": resolved_model,
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": augmented_system},
                {"role": "user", "content": user},
            ],
        }
        headers: dict[str, str] = {"content-type": "application/json"}
        secret = self._api_key.get_secret_value().strip()
        if secret:
            headers["authorization"] = f"Bearer {secret}"

        raw = await self._post_with_retry(body=body, headers=headers, timeout_s=params.timeout_s)
        return self._parse_response(raw=raw, schema=schema, model=resolved_model)

    @retry(
        retry=retry_if_exception_type(_RetryableHTTPError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    async def _post_with_retry(
        self,
        *,
        body: dict[str, object],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, object]:
        try:
            response = await self._client.post(
                "/chat/completions",
                json=body,
                headers=headers,
                timeout=timeout_s,
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            _log.warning("openai_compat_transient_error", error_type=type(exc).__name__)
            raise _RetryableHTTPError(str(exc)) from exc

        if response.status_code in _HTTP_RETRY_STATUSES:
            _log.warning("openai_compat_retryable_status", status_code=response.status_code)
            raise _RetryableHTTPError(f"HTTP {response.status_code}")
        if response.status_code >= httpx.codes.BAD_REQUEST:
            _log.warning("openai_compat_http_error", status_code=response.status_code)
            raise ExternalServiceError(f"OpenAI-compat API returned HTTP {response.status_code}")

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
        in_tok = int(usage.get("prompt_tokens", 0)) if isinstance(usage, dict) else 0
        out_tok = int(usage.get("completion_tokens", 0)) if isinstance(usage, dict) else 0
        return LLMResult(
            parsed=parsed,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=estimate_openai_compat_cost_usd(model, in_tok, out_tok),
        )
