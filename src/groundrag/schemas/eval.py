"""Pydantic schemas for evaluation datasets, experiment configs, and metrics."""

from datetime import datetime
from enum import StrEnum
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from groundrag.schemas.ingestion import ChunkingConfigDTO
from groundrag.schemas.retrieval import RetrievalMode


class EvalRunStatus(StrEnum):
    """Lifecycle status of an evaluation run."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class GoldEvidenceSpan(BaseModel):
    """Document-level character span representing ground-truth evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_source_uri: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if self.char_end <= self.char_start:
            msg = "char_end must be greater than char_start"
            raise ValueError(msg)
        return self


class EvalQuestionRecord(BaseModel):
    """Validated record for one line in `questions.jsonl`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1)
    answerable: bool
    reference_answer: str | None = None
    category: str = Field(min_length=1, max_length=64)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    gold_evidence: tuple[GoldEvidenceSpan, ...] = ()

    @model_validator(mode="after")
    def _validate_answerability(self) -> Self:
        if self.answerable and not self.gold_evidence:
            msg = f"Answerable question '{self.qid}' must include >= 1 gold_evidence span"
            raise ValueError(msg)
        if not self.answerable and self.gold_evidence:
            msg = f"Unanswerable question '{self.qid}' must have empty gold_evidence"
            raise ValueError(msg)
        return self


class LoadedEvalDataset(BaseModel):
    """Validated evaluation dataset bundle loaded from disk."""

    model_config = ConfigDict(frozen=True)

    name: str
    version: str
    path: str
    content_hash: str
    questions: tuple[EvalQuestionRecord, ...]


class EvalExperimentConfig(BaseModel):
    """Validated experiment YAML configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_name: str = Field(min_length=1, max_length=128)
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    corpus: str = Field(min_length=1)
    corpora_dir: str = "corpora"
    chunking: ChunkingConfigDTO = Field(default_factory=ChunkingConfigDTO)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str | None = None
    reranker_model: str | None = None
    retrieval_mode: RetrievalMode = RetrievalMode.DENSE
    rerank: bool = False
    top_k: int = Field(default=10, ge=1, le=50)
    k_prefetch: int = Field(default=30, ge=1, le=200)
    k_values: tuple[int, ...] = (1, 3, 5, 10)
    overlap_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    min_score_threshold: float = Field(default=0.0, ge=0.0)
    min_chunks_for_evidence: int = Field(default=1, ge=1, le=10)
    bootstrap_resamples: int = Field(default=500, ge=50, le=5000)
    seed: int = 42


class BootstrapCI(BaseModel):
    """Bootstrap confidence interval summary for an aggregate metric."""

    model_config = ConfigDict(frozen=True)

    mean: float
    ci_low: float
    ci_high: float


class AnswerEvalMetrics(BaseModel):
    """Aggregate answer-quality, citation, abstention, and cost metrics for full-pipeline eval."""

    model_config = ConfigDict(frozen=True)

    faithfulness: BootstrapCI | None = None
    citation_precision: BootstrapCI | None = None
    citation_coverage: BootstrapCI | None = None
    answer_correctness: BootstrapCI | None = None
    unanswerable_abstain_rate: float | None = None
    false_abstain_rate: float | None = None
    error_count: int = 0
    total_cost_usd: float = 0.0
    cost_per_query_usd: float = 0.0


class EvalAggregateMetrics(BaseModel):
    """Aggregate retrieval and optional answer metrics stored on `eval_runs`."""

    model_config = ConfigDict(frozen=True)

    question_count: int
    answerable_count: int
    unanswerable_count: int
    recall_at_k: dict[str, BootstrapCI]
    hit_rate_at_k: dict[str, BootstrapCI]
    mrr: BootstrapCI
    ndcg_at_k: dict[str, BootstrapCI]
    latency_p50_ms: float
    latency_p95_ms: float
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)
    answer_metrics: AnswerEvalMetrics | None = None


class EvalResultRecord(BaseModel):
    """Per-question evaluation outcome stored in `eval_results`."""

    model_config = ConfigDict(frozen=True)

    qid: str
    question_id: UUID | None = None
    agent_run_id: UUID | None = None
    answerable: bool
    category: str
    retrieved_chunk_ids: tuple[UUID, ...]
    retrieval_hits: tuple[bool, ...]
    recall_at_k: dict[str, float]
    mrr: float
    ndcg: float
    faithfulness: float | None = None
    citation_precision: float | None = None
    citation_coverage: float | None = None
    answer_correct: bool | None = None
    abstained: bool = False
    abstention_correct: bool | None = None
    abstain_reason: str | None = None
    error_type: str | None = None
    retrieval_attempts: int = 1
    final_recall_at_k: dict[str, float] | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0
    judge_rationale: str | None = None


class EvalRunSummary(BaseModel):
    """Complete summary returned by `EvalRunner` and persisted in `eval_runs`."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    dataset_id: UUID
    experiment_name: str
    dataset_name: str
    dataset_version: str
    git_sha: str
    status: EvalRunStatus
    config: dict[str, object] = Field(default_factory=dict)
    metrics: EvalAggregateMetrics
    results: tuple[EvalResultRecord, ...]
    started_at: datetime
    finished_at: datetime | None = None


class StoredEvalRunRow(BaseModel):
    """Completed evaluation run projection read back from `eval_runs` for reporting."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    experiment_name: str
    dataset_name: str
    dataset_version: str
    git_sha: str
    config: dict[str, object]
    metrics: EvalAggregateMetrics
    started_at: datetime
    finished_at: datetime | None = None


EvalRunMode = Literal["retrieval", "full"]


class CreateEvalRunRequest(BaseModel):
    """Request payload for `POST /api/v1/evals/runs`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_path: str | None = Field(default=None, min_length=1)
    config: EvalExperimentConfig | None = None
    mode: EvalRunMode = "retrieval"
    collection_name: str | None = None

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if (self.experiment_path is None) == (self.config is None):
            msg = "Provide exactly one of 'experiment_path' or 'config'."
            raise ValueError(msg)
        return self


class EvalRunAcceptedResponse(BaseModel):
    """Response payload for `POST /api/v1/evals/runs` (202 Accepted)."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    status: EvalRunStatus = EvalRunStatus.RUNNING


class EvalRunDetailResponse(BaseModel):
    """Response payload for `GET /api/v1/evals/runs/{run_id}`."""

    model_config = ConfigDict(frozen=True)

    run_id: UUID
    dataset_id: UUID
    experiment_name: str
    dataset_name: str
    dataset_version: str
    git_sha: str
    status: EvalRunStatus
    config: dict[str, object]
    metrics: EvalAggregateMetrics | None = None
    started_at: datetime
    finished_at: datetime | None = None
