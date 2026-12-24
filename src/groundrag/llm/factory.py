"""Factory for constructing `LLMClient` instances from application settings."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from groundrag.config import LLMProvider
from groundrag.errors import ConfigError
from groundrag.llm.anthropic import AnthropicLLMClient
from groundrag.llm.fake import FakeLLM
from groundrag.llm.openai_compat import OpenAICompatLLMClient

if TYPE_CHECKING:
    from pydantic import SecretStr

    from groundrag.llm.base import LLMClient


def parse_extra_body_json(raw_json: str) -> dict[str, object]:
    """Parse `LLM_EXTRA_BODY_JSON` into a provider request-body dict."""
    text = raw_json.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"LLM_EXTRA_BODY_JSON is invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("LLM_EXTRA_BODY_JSON must be a JSON object.")
    return {str(k): v for k, v in data.items()}


def build_llm_client(
    provider: LLMProvider,
    *,
    base_url: str,
    api_key: SecretStr,
    model: str,
    max_attempts: int = 3,
    min_max_tokens: int | None = None,
    max_timeout_s: float | None = None,
    extra_body: dict[str, object] | None = None,
) -> LLMClient:
    """Instantiate an `LLMClient` for the configured provider."""
    if provider == LLMProvider.FAKE:
        return FakeLLM(model_name=model or "fake-llm")
    if provider == LLMProvider.ANTHROPIC:
        return AnthropicLLMClient(api_key=api_key, model=model, base_url=base_url)
    return OpenAICompatLLMClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_attempts=max_attempts,
        min_max_tokens=min_max_tokens,
        max_timeout_s=max_timeout_s,
        extra_body=extra_body,
    )
