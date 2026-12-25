"""Application service for launching and inspecting evaluation runs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from groundrag.errors import DomainValidationError, NotFoundError
from groundrag.evaluation.dataset import load_eval_dataset, load_experiment_config
from groundrag.evaluation.runner import EvalRunner, resolve_git_sha

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from groundrag.llm.base import LLMClient, LLMParams
    from groundrag.repositories.eval_repo import EvalRepository
    from groundrag.schemas.eval import (
        CreateEvalRunRequest,
        EvalExperimentConfig,
        EvalRunDetailResponse,
        EvalRunMode,
        EvalRunSummary,
        LoadedEvalDataset,
    )
    from groundrag.services.query_service import QueryService
    from groundrag.services.retrieval_service import RetrievalService


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


class EvalService:
    """Coordinates evaluation run lifecycle (enqueue, execute, read)."""

    def __init__(
        self,
        eval_repo: EvalRepository,
        *,
        clock: Callable[[], datetime] = _utcnow,
        git_sha_provider: Callable[[], str] = resolve_git_sha,
    ) -> None:
        self._repo = eval_repo
        self._clock = clock
        self._git_sha_provider = git_sha_provider

    def resolve_config(self, request: CreateEvalRunRequest) -> EvalExperimentConfig:
        """Resolve an `EvalExperimentConfig` from inline config or YAML path."""
        if request.config is not None:
            return request.config
        if request.experiment_path is not None:
            return load_experiment_config(Path(request.experiment_path))
        msg = "Either 'experiment_path' or 'config' must be provided."
        raise DomainValidationError(msg)

    async def enqueue_run(
        self,
        request: CreateEvalRunRequest,
    ) -> tuple[UUID, UUID, dict[str, UUID], LoadedEvalDataset, EvalExperimentConfig]:
        """Validate config & dataset, upsert dataset, and create a RUNNING eval run."""
        config = self.resolve_config(request)
        dataset = load_eval_dataset(
            Path(config.dataset_path),
            name=config.dataset_name,
            version=config.dataset_version,
        )
        dataset_id, qid_map = await self._repo.upsert_dataset(dataset)
        run_config: dict[str, object] = {
            **config.model_dump(mode="json"),
            "dataset_content_hash": dataset.content_hash,
            "mode": request.mode,
        }
        run_id = await self._repo.create_eval_run(
            dataset_id=dataset_id,
            experiment_name=config.experiment_name,
            config=run_config,
            git_sha=self._git_sha_provider(),
            started_at=self._clock(),
        )
        return run_id, dataset_id, qid_map, dataset, config

    async def execute_run(
        self,
        *,
        run_id: UUID,
        dataset_id: UUID,
        qid_map: dict[str, UUID],
        dataset: LoadedEvalDataset,
        config: EvalExperimentConfig,
        mode: EvalRunMode,
        retrieval_service: RetrievalService,
        query_service: QueryService | None = None,
        judge_llm: LLMClient | None = None,
        judge_params: LLMParams | None = None,
        collection_name: str | None = None,
    ) -> EvalRunSummary:
        """Execute an enqueued evaluation run and mark FAILED on error."""
        runner = EvalRunner(
            self._repo,
            retrieval_service,
            clock=self._clock,
            git_sha_provider=self._git_sha_provider,
        )
        try:
            if mode == "full":
                if query_service is None or judge_llm is None:
                    msg = "Full evaluation mode requires query_service and judge_llm."
                    raise DomainValidationError(msg)
                return await runner.run_full_eval(
                    dataset,
                    config,
                    query_service=query_service,
                    judge_llm=judge_llm,
                    judge_params=judge_params,
                    collection_name=collection_name,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    qid_map=qid_map,
                )
            return await runner.run_retrieval_eval(
                dataset,
                config,
                collection_name=collection_name,
                run_id=run_id,
                dataset_id=dataset_id,
                qid_map=qid_map,
            )
        except Exception:
            await self._repo.fail_eval_run(run_id, finished_at=self._clock())
            raise

    async def get_run(self, run_id: UUID) -> EvalRunDetailResponse:
        """Return an evaluation run by ID, or raise `NotFoundError`."""
        run = await self._repo.get_eval_run(run_id)
        if run is None:
            raise NotFoundError(f"Evaluation run '{run_id}' was not found.")
        return run
