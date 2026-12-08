"""Stub consequential tool (`create_ticket`) demonstrating the human approval gate."""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from groundrag.tools.base import ToolResult


class CreateTicketArgs(BaseModel):
    """Strict argument schema for `create_ticket` (`extra="forbid"`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2000)
    priority: Literal["low", "medium", "high"] = "medium"


class CreateTicketTool:
    """Consequential stub tool requiring an approved DB row before execution."""

    name: str = "create_ticket"
    description: str = "Create a support or documentation issue ticket (requires human approval)."
    consequential: bool = True
    args_schema: type[BaseModel] = CreateTicketArgs

    async def run(self, args: BaseModel) -> ToolResult:
        """Create a stub ticket after approval has been granted."""
        validated = CreateTicketArgs.model_validate(args.model_dump())
        ticket_id = f"TICKET-{str(uuid4())[:8].upper()}"
        return ToolResult(
            tool_name=self.name,
            output={
                "ticket_id": ticket_id,
                "title": validated.title,
                "priority": validated.priority,
                "status": "created",
            },
            summary=(f"Created {ticket_id} ({validated.priority} priority): {validated.title}"),
        )
