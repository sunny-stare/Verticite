"""Tool protocol and immutable execution result schema."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence


class ToolResult(BaseModel):
    """Structured output returned by a bounded tool execution."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    output: dict[str, object]
    summary: str
    is_error: bool = False


class Tool(Protocol):
    """Bounded tool contract per `ARCHITECTURE.md` §6.4."""

    name: str
    description: str
    consequential: bool
    args_schema: type[BaseModel]

    async def run(self, args: BaseModel) -> ToolResult:
        """Execute the tool with Pydantic-validated arguments."""
        ...


class DocLookupMatch(BaseModel):
    """Read-only document/section record returned by `DocLookupProvider`."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    title: str
    source_uri: str
    section_path: tuple[str, ...]
    snippet: str


class DocLookupProvider(Protocol):
    """Read-only lookup dependency injected into `DocLookupTool`."""

    async def lookup(
        self,
        *,
        document_title: str | None = None,
        section_prefix: str | None = None,
        limit: int = 3,
    ) -> Sequence[DocLookupMatch]:
        """Return matching document sections."""
        ...
