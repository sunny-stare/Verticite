"""Prompt template loader and structured-output validation helpers."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from groundrag.errors import ConfigError, ExternalServiceError

if TYPE_CHECKING:
    from groundrag.llm.base import LLMClient, LLMParams, LLMResult

T = TypeVar("T", bound=BaseModel)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class PromptTemplate(BaseModel):
    """Parsed versioned prompt template with system and user sections."""

    model_config = ConfigDict(frozen=True)

    name: str
    version: str
    system: str
    user: str

    def render(self, **variables: str) -> tuple[str, str]:
        """Render system and user strings using explicit delimited placeholders."""
        rendered_system = self.system
        rendered_user = self.user
        for key, value in variables.items():
            token = "{" + key + "}"
            rendered_system = rendered_system.replace(token, value)
            rendered_user = rendered_user.replace(token, value)
        return rendered_system, rendered_user


@lru_cache(maxsize=32)
def load_prompt(name: str) -> PromptTemplate:
    """Load and parse a versioned markdown prompt template from `llm/prompts/`."""
    path = _PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        msg = f"Prompt template '{name}' not found at {path}"
        raise ConfigError(msg)
    raw = path.read_text(encoding="utf-8")
    if "---SYSTEM---" not in raw or "---USER---" not in raw:
        msg = f"Prompt template '{name}' missing ---SYSTEM--- or ---USER--- delimiters"
        raise ConfigError(msg)

    header, rest = raw.split("---SYSTEM---", maxsplit=1)
    system_part, user_part = rest.split("---USER---", maxsplit=1)
    version = "v1"
    for line in header.splitlines():
        if line.strip().lower().startswith("version:"):
            version = line.split(":", maxsplit=1)[1].strip()
            break

    return PromptTemplate(
        name=name,
        version=version,
        system=system_part.strip(),
        user=user_part.strip(),
    )


def extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object string from raw LLM text (handling code fences)."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE_RE.sub("", stripped).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return stripped[start : end + 1]
    return stripped


def validate_json_schema[T: BaseModel](raw_text: str, schema: type[T]) -> T:
    """Parse raw JSON text and validate against a Pydantic schema."""
    payload = extract_json_payload(raw_text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        msg = f"LLM output is not valid JSON: {exc.msg}"
        raise ExternalServiceError(msg) from exc
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        msg = f"LLM output failed {schema.__name__} validation"
        raise ExternalServiceError(msg) from exc


async def generate_structured_with_retry[T: BaseModel](
    llm: LLMClient,
    *,
    system: str,
    user: str,
    schema: type[T],
    params: LLMParams,
    max_retries: int = 2,
) -> LLMResult[T]:
    """Call `LLMClient.generate_structured` with bounded retry on validation/service failure."""
    last_exc: Exception | None = None
    attempts = max(1, max_retries + 1)
    for attempt_idx in range(attempts):
        attempt_params = (
            params
            if attempt_idx == 0
            else params.model_copy(
                update={"temperature": min(1.0, max(params.temperature, 0.2 * attempt_idx))}
            )
        )
        try:
            return await llm.generate_structured(
                system=system,
                user=user,
                schema=schema,
                params=attempt_params,
            )
        except ExternalServiceError as exc:
            if not exc.retryable:
                raise
            last_exc = exc
        except ValidationError as exc:
            last_exc = exc
    msg = f"Structured LLM call failed after {attempts} attempt(s): {last_exc}"
    raise ExternalServiceError(msg) from last_exc
