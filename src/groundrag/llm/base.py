"""Provider-agnostic LLMClient protocol and parameter/result models."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T", bound=BaseModel)


class LLMParams(BaseModel):
    """Parameters controlling a single LLM generation call."""

    model_config = ConfigDict(frozen=True)

    model: str = ""
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    timeout_s: float = Field(default=30.0, gt=0.0)


class LLMResult[T: BaseModel](BaseModel):
    """Validated structured output and usage accounting from an LLM call."""

    model_config = ConfigDict(frozen=True)

    parsed: T
    model: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class LLMClient(Protocol):
    """Provider-agnostic structured generation contract."""

    async def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        params: LLMParams,
    ) -> LLMResult[T]:
        """Generate and validate a structured response against `schema`."""
        ...
