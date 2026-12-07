"""Deterministic FakeLLM implementation for unit and smoke tests."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from typing import TypeVar

from pydantic import BaseModel

from groundrag.errors import ExternalServiceError
from groundrag.llm.base import LLMParams, LLMResult

T = TypeVar("T", bound=BaseModel)
ResponseFactory = Callable[[str, str, type[BaseModel]], BaseModel]


class FakeLLM:
    """Scriptable in-memory LLMClient returning validated Pydantic models."""

    def __init__(
        self,
        responses: Sequence[BaseModel] = (),
        *,
        responder: ResponseFactory | None = None,
        model_name: str = "fake-llm",
    ) -> None:
        self._queue: deque[BaseModel] = deque(responses)
        self._responder = responder
        self._model_name = model_name
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    async def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        params: LLMParams,
    ) -> LLMResult[T]:
        """Return next scripted response validated against `schema`."""
        self.calls.append((system, user, schema))
        if self._responder is not None:
            raw_obj = self._responder(system, user, schema)
        elif self._queue:
            raw_obj = self._queue.popleft()
        else:
            msg = "FakeLLM response queue is exhausted"
            raise ExternalServiceError(msg)

        parsed = schema.model_validate(raw_obj.model_dump())
        input_tokens = max(1, (len(system) + len(user)) // 4)
        output_tokens = max(1, len(parsed.model_dump_json()) // 4)
        return LLMResult(
            parsed=parsed,
            model=params.model or self._model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
        )
