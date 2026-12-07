"""Unit tests for the Typer CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from typer.testing import CliRunner

from groundrag import cli
from groundrag.schemas.ingestion import IngestionCounts, IngestionJobResponse, JobStatus

if TYPE_CHECKING:
    import pytest


def test_cli_ingest_invokes_runner_and_outputs_json(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = IngestionJobResponse(
        id=uuid4(),
        corpus_id=uuid4(),
        status=JobStatus.COMPLETED,
        counts=IngestionCounts(docs_seen=3, docs_ingested=3, chunks_created=10),
        started_at=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        finished_at=datetime(2026, 12, 7, 12, 1, tzinfo=UTC),
    )

    async def _fake_run(request: object, settings: object) -> IngestionJobResponse:
        del request, settings
        return expected

    monkeypatch.setattr(cli, "run_ingest_command", _fake_run)
    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["--corpus", "pg_sample", "--chunk-size", "100", "--overlap", "10"],
    )
    assert result.exit_code == 0
    assert str(expected.id) in result.output
    assert '"status": "completed"' in result.output
