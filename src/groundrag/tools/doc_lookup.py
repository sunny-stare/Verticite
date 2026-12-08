"""Read-only structured document/section lookup tool."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from groundrag.errors import DomainValidationError
from groundrag.tools.base import ToolResult

if TYPE_CHECKING:
    from groundrag.tools.base import DocLookupProvider


class DocLookupArgs(BaseModel):
    """Strict argument schema for `doc_lookup` (`extra="forbid"`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_title: str | None = Field(default=None, min_length=1, max_length=200)
    section_prefix: str | None = Field(default=None, min_length=1, max_length=200)
    limit: int = Field(default=3, ge=1, le=10)


class DocLookupTool:
    """Read-only structured lookup by document title or section prefix."""

    name: str = "doc_lookup"
    description: str = "Look up indexed documents or sections by title or section prefix."
    consequential: bool = False
    args_schema: type[BaseModel] = DocLookupArgs

    def __init__(self, provider: DocLookupProvider) -> None:
        self._provider = provider

    async def run(self, args: BaseModel) -> ToolResult:
        """Execute structured document lookup."""
        validated = DocLookupArgs.model_validate(args.model_dump())
        if validated.document_title is None and validated.section_prefix is None:
            raise DomainValidationError(
                "doc_lookup requires at least one of 'document_title' or 'section_prefix'."
            )
        matches = await self._provider.lookup(
            document_title=validated.document_title,
            section_prefix=validated.section_prefix,
            limit=validated.limit,
        )
        serialized = [m.model_dump(mode="json") for m in matches]
        summary = (
            f"Found {len(serialized)} matching section(s): "
            + "; ".join(f"{m.title}: {m.snippet[:120]}" for m in matches)
            if matches
            else "No matching document sections found."
        )
        return ToolResult(
            tool_name=self.name,
            output={"matches": serialized, "count": len(serialized)},
            summary=summary,
        )
