"""Evaluation dataset and experiment YAML loaders with strict validation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import yaml
from pydantic import ValidationError

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.ingestion.cleaning import sha256_bytes
from groundrag.schemas.eval import (
    EvalExperimentConfig,
    EvalQuestionRecord,
    LoadedEvalDataset,
)

if TYPE_CHECKING:
    from pathlib import Path


def load_eval_dataset(
    dataset_dir: Path,
    *,
    name: str,
    version: str,
) -> LoadedEvalDataset:
    """Load and validate `questions.jsonl` and compute its SHA-256 content hash."""
    questions_path = dataset_dir / "questions.jsonl"
    if not questions_path.is_file():
        raise NotFoundError(f"Evaluation dataset not found: {questions_path}")

    raw_bytes = questions_path.read_bytes()
    content_hash = sha256_bytes(raw_bytes)
    lines = raw_bytes.decode("utf-8").splitlines()

    records: list[EvalQuestionRecord] = []
    seen_qids: set[str] = set()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            record = EvalQuestionRecord.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DomainValidationError(
                f"Invalid eval question at {questions_path}:{line_no}: {exc}",
            ) from exc
        if record.qid in seen_qids:
            raise DomainValidationError(f"Duplicate qid '{record.qid}' in {questions_path}")
        seen_qids.add(record.qid)
        records.append(record)

    if not records:
        raise DomainValidationError(f"Evaluation dataset is empty: {questions_path}")

    return LoadedEvalDataset(
        name=name,
        version=version,
        path=dataset_dir.as_posix(),
        content_hash=content_hash,
        questions=tuple(records),
    )


def validate_dataset_stats(
    dataset: LoadedEvalDataset,
    *,
    min_questions: int = 50,
    min_unanswerable_ratio: float = 0.15,
) -> None:
    """Enforce dataset size and minimum unanswerable fraction constraints."""
    total = len(dataset.questions)
    if total < min_questions:
        raise DomainValidationError(
            f"Dataset has {total} questions; expected at least {min_questions}.",
        )
    unanswerable = sum(1 for q in dataset.questions if not q.answerable)
    ratio = unanswerable / total
    if ratio < min_unanswerable_ratio:
        raise DomainValidationError(
            f"Unanswerable ratio {ratio:.2%} is below minimum {min_unanswerable_ratio:.0%}.",
        )


def load_experiment_config(path: Path) -> EvalExperimentConfig:
    """Load and validate an experiment YAML configuration file."""
    if not path.is_file():
        raise NotFoundError(f"Experiment config not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return EvalExperimentConfig.model_validate(loaded)
    except (yaml.YAMLError, ValidationError) as exc:
        raise DomainValidationError(f"Invalid experiment config '{path}': {exc}") from exc
