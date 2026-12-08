"""Tool registry with strict Pydantic argument validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ValidationError

from groundrag.errors import DomainValidationError, NotFoundError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import BaseModel

    from groundrag.tools.base import Tool


class ToolRegistry:
    """Registry of bounded tools indexed by unique tool name."""

    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool:
        """Return registered tool by name or raise NotFoundError."""
        tool = self._tools.get(name)
        if tool is None:
            raise NotFoundError(f"Tool '{name}' is not registered.")
        return tool

    def list_tools(self) -> tuple[Tool, ...]:
        """Return all registered tools."""
        return tuple(self._tools.values())

    def describe_for_prompt(self) -> str:
        """Render concise tool descriptions for the `classify` / `tools` prompt."""
        if not self._tools:
            return "(no tools registered)"
        lines: list[str] = []
        for tool in self._tools.values():
            schema_json = tool.args_schema.model_json_schema()
            lines.append(
                f"- {tool.name} (consequential={tool.consequential}): {tool.description} "
                f"Args schema: {schema_json}"
            )
        return "\n".join(lines)

    def validate_args(self, name: str, raw_args: dict[str, object]) -> BaseModel:
        """Validate raw tool arguments against the tool's strict Pydantic schema."""
        tool = self.get(name)
        try:
            return tool.args_schema.model_validate(raw_args)
        except ValidationError as exc:
            raise DomainValidationError(f"Invalid arguments for tool '{name}': {exc}") from exc
