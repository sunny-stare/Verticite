"""Generate Markdown + CSV comparison reports from `eval_runs` (or saved JSON summaries)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Annotated

import typer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from groundrag.config import Settings  # noqa: E402
from groundrag.db.session import create_engine, create_session_factory  # noqa: E402
from groundrag.evaluation.report import (  # noqa: E402
    EvalReportRow,
    render_answer_markdown_table,
    render_csv,
    render_markdown_table,
    row_from_stored_run,
)
from groundrag.repositories.eval_repo import SqlAlchemyEvalRepository  # noqa: E402
from groundrag.schemas.eval import EvalRunSummary, StoredEvalRunRow  # noqa: E402

app = typer.Typer(add_completion=False)


async def _load_runs_from_db(
    settings: Settings,
    *,
    dataset_name: str | None,
    dataset_version: str | None,
) -> list[StoredEvalRunRow]:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        async with session_factory() as session:
            repo = SqlAlchemyEvalRepository(session)
            return await repo.list_completed_runs(
                dataset_name=dataset_name,
                dataset_version=dataset_version,
            )
    finally:
        await engine.dispose()


def _load_runs_from_json_dir(
    json_dir: Path,
    *,
    dataset_name: str | None,
    dataset_version: str | None,
    include_fakes: bool = False,
) -> list[StoredEvalRunRow]:
    rows: list[StoredEvalRunRow] = []
    for path in sorted(json_dir.glob("*.json")):
        summary = EvalRunSummary.model_validate_json(path.read_text(encoding="utf-8"))
        if not include_fakes and summary.config.get("is_fake_smoke") is True:
            continue
        if dataset_name is not None and summary.dataset_name != dataset_name:
            continue
        if dataset_version is not None and summary.dataset_version != dataset_version:
            continue
        rows.append(
            StoredEvalRunRow(
                run_id=summary.run_id,
                experiment_name=summary.experiment_name,
                dataset_name=summary.dataset_name,
                dataset_version=summary.dataset_version,
                git_sha=summary.git_sha,
                config=summary.config,
                metrics=summary.metrics,
                started_at=summary.started_at,
                finished_at=summary.finished_at,
            )
        )
    return rows


def build_report_rows(
    runs: list[StoredEvalRunRow],
    *,
    latest_per_experiment: bool = True,
) -> list[EvalReportRow]:
    """Convert run records to flat rows, optionally keeping only the latest run per experiment."""
    selected = runs
    if latest_per_experiment:
        by_name: dict[str, StoredEvalRunRow] = {}
        for run in runs:
            by_name[run.experiment_name] = run
        selected = list(by_name.values())
    return [row_from_stored_run(run) for run in selected]


@app.command()
def main(
    *,
    dataset_name: Annotated[str | None, typer.Option("--dataset-name")] = None,
    dataset_version: Annotated[str | None, typer.Option("--dataset-version")] = None,
    json_dir: Annotated[Path | None, typer.Option("--json-dir")] = None,
    markdown_out: Annotated[Path | None, typer.Option("--markdown-out")] = None,
    csv_out: Annotated[Path | None, typer.Option("--csv-out")] = None,
    include_fakes: Annotated[
        bool,
        typer.Option("--include-fakes", help="Include fake-smoke runs (never for benchmarks)"),
    ] = False,
) -> None:
    """Build comparison Markdown and CSV tables from completed `eval_runs`."""
    settings = Settings()
    runs = (
        _load_runs_from_json_dir(
            json_dir,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            include_fakes=include_fakes,
        )
        if json_dir is not None
        else [
            r
            for r in asyncio.run(
                _load_runs_from_db(
                    settings,
                    dataset_name=dataset_name,
                    dataset_version=dataset_version,
                )
            )
            if include_fakes or r.config.get("is_fake_smoke") is not True
        ]
    )
    rows = build_report_rows(runs, latest_per_experiment=True)
    md = render_markdown_table(rows)
    if any(r.faithfulness is not None or r.answer_correctness is not None for r in rows):
        md = (
            md
            + "\n## Answer Quality, Citations, Abstention & Cost\n\n"
            + render_answer_markdown_table(rows)
        )
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        csv_out.write_text(render_csv(rows), encoding="utf-8")
    typer.echo(md, nl=False)


if __name__ == "__main__":
    app()
