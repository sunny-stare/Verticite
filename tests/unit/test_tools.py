"""Unit tests for bounded tools (`calculator`, `doc_lookup`, `create_ticket`) and registry."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.tools.base import DocLookupMatch
from groundrag.tools.calculator import CalculatorArgs, CalculatorTool, safe_evaluate_expression
from groundrag.tools.consequential import CreateTicketArgs, CreateTicketTool
from groundrag.tools.doc_lookup import DocLookupArgs, DocLookupTool
from groundrag.tools.registry import ToolRegistry


class _FakeDocProvider:
    async def lookup(
        self,
        *,
        document_title: str | None = None,
        section_prefix: str | None = None,
        limit: int = 3,
    ) -> list[DocLookupMatch]:
        _ = document_title, section_prefix, limit
        return [
            DocLookupMatch(
                document_id="doc-1",
                title="11.2 Index Types",
                source_uri="corpus://pg16/indexes.md",
                section_path=("Chapter 11", "11.2 Index Types"),
                snippet="PostgreSQL provides B-tree, Hash, GiST, SP-GiST, GIN, and BRIN.",
            )
        ]


async def test_calculator_happy_path_and_safety_rejections() -> None:
    tool = CalculatorTool()
    res = await tool.run(CalculatorArgs(expression="(10 + 5) * 2 - 4 / 2"))
    assert res.output["result"] == 28.0
    assert "28" in res.summary

    for dangerous in (
        "__import__('os').system('echo hi')",
        "(1).__class__.__mro__",
        "open('/etc/passwd')",
        "x + 1",
        "2 ** 5000",
        "10000000 ** 2",
        "1 / 0",
        "True + 1",
        "1 +",
    ):
        with pytest.raises(DomainValidationError):
            safe_evaluate_expression(dangerous)


def test_tool_args_reject_extra_fields() -> None:
    with pytest.raises(ValidationError):
        CalculatorArgs.model_validate({"expression": "1+1", "extra_field": "bad"})
    with pytest.raises(ValidationError):
        DocLookupArgs.model_validate({"document_title": "Indexes", "unknown": 1})
    with pytest.raises(ValidationError):
        CreateTicketArgs.model_validate({"title": "Bug", "description": "Details", "sneaky": True})


async def test_doc_lookup_and_consequential_tool_and_registry() -> None:
    lookup_tool = DocLookupTool(_FakeDocProvider())
    res = await lookup_tool.run(DocLookupArgs(document_title="Index"))
    assert res.output["count"] == 1
    assert "11.2 Index Types" in res.summary

    with pytest.raises(DomainValidationError):
        await lookup_tool.run(DocLookupArgs())

    ticket_tool = CreateTicketTool()
    assert ticket_tool.consequential is True
    ticket_res = await ticket_tool.run(
        CreateTicketArgs(title="Update docs", description="Clarify GIN", priority="high")
    )
    assert str(ticket_res.output["ticket_id"]).startswith("TICKET-")

    registry = ToolRegistry([CalculatorTool(), lookup_tool, ticket_tool])
    assert len(registry.list_tools()) == 3
    with pytest.raises(NotFoundError):
        registry.get("nonexistent")
    with pytest.raises(DomainValidationError):
        registry.validate_args("calculator", {"expression": "1+1", "unexpected": 1})
