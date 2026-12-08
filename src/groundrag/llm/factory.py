"""Factory for constructing `LLMClient` instances from application settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from groundrag.config import LLMProvider
from groundrag.llm.anthropic import AnthropicLLMClient
from groundrag.llm.fake import FakeLLM
from groundrag.llm.openai_compat import OpenAICompatLLMClient

if TYPE_CHECKING:
    from pydantic import SecretStr

    from groundrag.llm.base import LLMClient


def build_llm_client(
    provider: LLMProvider,
    *,
    base_url: str,
    api_key: SecretStr,
    model: str,
) -> LLMClient:
    """Instantiate an `LLMClient` for the configured provider."""
    if provider == LLMProvider.FAKE:
        return FakeLLM(model_name=model or "fake-llm")
    if provider == LLMProvider.ANTHROPIC:
        return AnthropicLLMClient(api_key=api_key, model=model, base_url=base_url)
    return OpenAICompatLLMClient(base_url=base_url, api_key=api_key, model=model)
