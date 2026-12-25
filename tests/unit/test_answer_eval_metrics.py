"""Unit tests for faithfulness, citation metrics, answer correctness, and EvalRunner."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest

from groundrag.embeddings.base import FakeEmbedder, FakeSparseEmbedder
from groundrag.errors import DomainValidationError, ExternalServiceError
from groundrag.evaluation.answer_metrics import (
    CorrectnessJudgeOutput,
    compute_abstention_rates,
    compute_human_agreement,
    evaluate_abstention,
    evaluate_correctness,
)
from groundrag.evaluation.citation_metrics import citation_coverage, citation_precision
from groundrag.evaluation.dataset import load_eval_dataset, load_experiment_config
from groundrag.evaluation.faithfulness import (
    ClaimSupportItem,
    FaithfulnessJudgeOutput,
    compute_faithfulness_score,
    evaluate_faithfulness,
)
from groundrag.evaluation.runner import EvalRunner
from groundrag.llm.fake import FakeLLM
from groundrag.retrieval.dense import DenseRetriever
from groundrag.retrieval.hybrid import HybridRetriever
from groundrag.schemas.agent import (
    AbstainReason,
    AgentRunStatus,
    AnswerPayload,
    Citation,
    CitationTraceDTO,
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    GradeEvidenceOutput,
    QueryClass,
)
from groundrag.schemas.ingestion import IngestRequest
from groundrag.services.indexing_service import IndexingService
from groundrag.services.ingestion_service import IngestionService
from groundrag.services.query_service import QueryService
from groundrag.services.retrieval_service import RetrievalService
from tests.fakes import (
    InMemoryAgentRepository,
    InMemoryEvalRepository,
    InMemoryIndexRepository,
    InMemoryIngestionRepository,
    InMemoryVectorStore,
)

if TYPE_CHECKING:
    from pydantic import BaseModel


def test_citation_and_abstention_hand_computed_metrics() -> None:
    cits = [
        CitationTraceDTO(
            chunk_id=uuid4(),
            ordinal=1,
            quote="q1",
            claim_text="c1",
            validated=True,
            validation_method="m",
        ),
        CitationTraceDTO(
            chunk_id=uuid4(),
            ordinal=2,
            quote="q2",
            claim_text="c2",
            validated=True,
            validation_method="m",
        ),
        CitationTraceDTO(
            chunk_id=uuid4(),
            ordinal=3,
            quote="q3",
            claim_text="c3",
            validated=False,
            validation_method="m",
        ),
    ]
    assert citation_precision(cits) == pytest.approx(2.0 / 3.0)
    assert citation_precision([]) is None
    assert citation_coverage(total_claims=4, cited_claims=2) == pytest.approx(0.5)
    assert citation_coverage(total_claims=0, cited_claims=0) is None

    assert evaluate_abstention(answerable=False, abstained=True) is True
    assert evaluate_abstention(answerable=False, abstained=False) is False
    assert evaluate_abstention(answerable=True, abstained=False) is True
    assert evaluate_abstention(answerable=True, abstained=True) is False

    unans_rate, false_abs = compute_abstention_rates(
        [(True, False), (True, True), (False, True), (False, False)]
    )
    assert unans_rate == pytest.approx(0.5)
    assert false_abs == pytest.approx(0.5)


def test_human_spot_check_agreement_20_samples() -> None:
    # 20-sample spot check: 18 agreements (14 both True, 4 both False), 2 disagreements
    judge = [True] * 14 + [False] * 4 + [True, False]
    human = [True] * 14 + [False] * 4 + [False, True]
    report = compute_human_agreement(judge, human)
    assert report.sample_size == 20
    assert report.raw_agreement == pytest.approx(0.90)
    # p_obs = 0.90; p_yes = 15/20 = 0.75 for both -> p_exp = 0.75^2 + 0.25^2 = 0.625
    # kappa = (0.90 - 0.625) / (1 - 0.625) = 0.275 / 0.375 = 0.7333...
    assert report.cohens_kappa == pytest.approx(0.275 / 0.375)

    with pytest.raises(DomainValidationError):
        compute_human_agreement([True], [True, False])


async def test_faithfulness_and_correctness_evaluators() -> None:
    assert compute_faithfulness_score([]) == 0.0
    claims = (
        ClaimSupportItem(claim="c1", supported=True),
        ClaimSupportItem(claim="c2", supported=False),
        ClaimSupportItem(claim="c3", supported=True),
    )
    assert compute_faithfulness_score(claims) == pytest.approx(2.0 / 3.0)

    abstained = AnswerPayload(
        run_id=uuid4(),
        status=AgentRunStatus.ABSTAINED,
        answer="Cannot answer.",
        abstain_reason=AbstainReason.INSUFFICIENT_EVIDENCE,
    )
    abstained_rep = await evaluate_faithfulness(abstained, FakeLLM())
    assert abstained_rep.score is None

    answered = AnswerPayload(
        run_id=uuid4(),
        status=AgentRunStatus.ANSWERED,
        answer="B-tree handles equality [1].",
        citations=(
            Citation(
                marker=1,
                chunk_id=uuid4(),
                document_title="Indexes",
                source_uri="corpus://indexes.md",
                quote="B-tree handles equality",
            ),
        ),
    )
    judge = FakeLLM(
        [
            FaithfulnessJudgeOutput(claims=claims),
            CorrectnessJudgeOutput(correct=True, rationale="Accurate."),
        ]
    )
    f_rep = await evaluate_faithfulness(answered, judge)
    assert f_rep.score == pytest.approx(2.0 / 3.0)
    c_res = await evaluate_correctness(
        query="What does B-tree handle?",
        answer_text=answered.answer,
        reference_answer="Equality queries.",
        judge_llm=judge,
    )
    assert c_res.correct is True


async def test_eval_runner_full_pipeline_on_mini_dataset() -> None:
    cfg = load_experiment_config(Path("eval/experiments/smoke.yaml"))
    dataset = load_eval_dataset(
        Path(cfg.dataset_path), name=cfg.dataset_name, version=cfg.dataset_version
    )
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    eval_repo = InMemoryEvalRepository(ing_repo)
    embedder = FakeEmbedder(dim=64)
    sparse = FakeSparseEmbedder()
    store = InMemoryVectorStore()

    await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
        IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
    )
    col = await IndexingService(idx_repo, embedder, store, sparse_embedder=sparse).index_corpus(
        cfg.corpus, cfg.chunking
    )

    dense_ret = DenseRetriever(embedder, store)
    hybrid_ret = HybridRetriever(embedder, sparse, store)
    ret_svc = RetrievalService(
        idx_repo, dense_ret, hybrid_retriever=hybrid_ret, default_dense_model=embedder.name
    )

    passage_re = re.compile(r'<passage[^>]*chunk_id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.DOTALL)

    def _responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is ClassifyOutput:
            if "redis" in user.lower() or "mysql" in user.lower():
                return ClassifyOutput(query_class=QueryClass.OUT_OF_SCOPE)
            return ClassifyOutput(query_class=QueryClass.FACTUAL)
        if schema is GradeEvidenceOutput:
            return GradeEvidenceOutput(sufficient=True)
        if schema is GenerateOutput:
            m = passage_re.search(user)
            assert m is not None
            cid = UUID(m.group(1))
            quote = " ".join(m.group(2).split()[:5])
            return GenerateOutput(
                answer=f"Fact: {quote} [1].",
                citations=(DraftCitation(marker=1, chunk_id=cid, quote=quote),),
            )
        if schema is FaithfulnessJudgeOutput:
            return FaithfulnessJudgeOutput(claims=(ClaimSupportItem(claim="Fact", supported=True),))
        if schema is CorrectnessJudgeOutput:
            return CorrectnessJudgeOutput(correct=True, rationale="OK")
        raise AssertionError(schema)

    fake_llm = FakeLLM(responder=_responder)
    query_svc = QueryService(
        agent_repo=InMemoryAgentRepository(),
        index_repo=idx_repo,
        llm=fake_llm,
        dense_retriever=dense_ret,
        hybrid_retriever=hybrid_ret,
        default_dense_model=embedder.name,
        llm_model="fake-llm",
    )
    runner = EvalRunner(
        eval_repo,
        ret_svc,
        clock=lambda: datetime(2026, 12, 9, 0, 0, tzinfo=UTC),
    )
    summary = await runner.run_full_eval(
        dataset,
        cfg,
        query_service=query_svc,
        judge_llm=fake_llm,
        collection_name=col.name,
    )
    assert summary.metrics.answer_metrics is not None
    am = summary.metrics.answer_metrics
    assert am.faithfulness is not None
    assert am.faithfulness.mean == pytest.approx(1.0)
    assert am.citation_precision is not None
    assert am.citation_precision.mean == pytest.approx(1.0)
    assert am.unanswerable_abstain_rate == pytest.approx(1.0)
    assert am.false_abstain_rate == pytest.approx(0.0)


async def test_faithfulness_uses_full_chunk_text_and_reports_cited_claims() -> None:
    cid = uuid4()
    answered = AnswerPayload(
        run_id=uuid4(),
        status=AgentRunStatus.ANSWERED,
        answer="B-tree supports equality, range, and sorting [1].",
        citations=(
            Citation(
                marker=1,
                chunk_id=cid,
                document_title="Indexes",
                source_uri="corpus://indexes.md",
                quote="B-tree supports equality",
            ),
        ),
    )
    judge = FakeLLM(
        [
            FaithfulnessJudgeOutput(
                claims=(
                    ClaimSupportItem(claim="equality", supported=True, cited=True),
                    ClaimSupportItem(claim="range", supported=True, cited=True),
                    ClaimSupportItem(claim="sorting", supported=True, cited=True),
                )
            )
        ]
    )
    rep = await evaluate_faithfulness(
        answered,
        judge,
        chunk_texts={cid: "B-tree supports equality, range queries, and sorting operations."},
    )
    assert rep.total_claims == 3
    assert rep.cited_claims == 3
    assert rep.score == pytest.approx(1.0)
    assert "sorting operations" in judge.calls[0][1]


async def test_eval_runner_isolates_infra_and_judge_errors() -> None:
    cfg = load_experiment_config(Path("eval/experiments/smoke.yaml"))
    dataset = load_eval_dataset(
        Path(cfg.dataset_path), name=cfg.dataset_name, version=cfg.dataset_version
    )
    ing_repo = InMemoryIngestionRepository()
    idx_repo = InMemoryIndexRepository(ing_repo)
    eval_repo = InMemoryEvalRepository(ing_repo)
    embedder = FakeEmbedder(dim=64)
    sparse = FakeSparseEmbedder()
    store = InMemoryVectorStore()

    await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
        IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
    )
    col = await IndexingService(idx_repo, embedder, store, sparse_embedder=sparse).index_corpus(
        cfg.corpus, cfg.chunking
    )
    dense_ret = DenseRetriever(embedder, store)
    hybrid_ret = HybridRetriever(embedder, sparse, store)
    ret_svc = RetrievalService(
        idx_repo, dense_ret, hybrid_retriever=hybrid_ret, default_dense_model=embedder.name
    )

    passage_re = re.compile(r'<passage[^>]*chunk_id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.DOTALL)
    classify_calls = 0

    def _agent_responder(_sys: str, user: str, schema: type[BaseModel]) -> BaseModel:
        nonlocal classify_calls
        if schema is ClassifyOutput:
            classify_calls += 1
            if classify_calls == 1:
                raise TimeoutError("simulated timeout")
            if "redis" in user.lower() or "mysql" in user.lower():
                return ClassifyOutput(query_class=QueryClass.OUT_OF_SCOPE)
            return ClassifyOutput(query_class=QueryClass.FACTUAL)
        if schema is GradeEvidenceOutput:
            return GradeEvidenceOutput(sufficient=True)
        if schema is GenerateOutput:
            m = passage_re.search(user)
            assert m is not None
            cid = UUID(m.group(1))
            quote = " ".join(m.group(2).split()[:5])
            return GenerateOutput(
                answer=f"Fact: {quote} [1].",
                citations=(DraftCitation(marker=1, chunk_id=cid, quote=quote),),
            )
        raise AssertionError(schema)

    def _judge_responder(_sys: str, _user: str, schema: type[BaseModel]) -> BaseModel:
        if schema is FaithfulnessJudgeOutput:
            raise ExternalServiceError("judge 429")
        if schema is CorrectnessJudgeOutput:
            return CorrectnessJudgeOutput(correct=True, rationale="OK")
        raise AssertionError(schema)

    query_svc = QueryService(
        agent_repo=InMemoryAgentRepository(),
        index_repo=idx_repo,
        llm=FakeLLM(responder=_agent_responder),
        dense_retriever=dense_ret,
        hybrid_retriever=hybrid_ret,
        default_dense_model=embedder.name,
        llm_model="fake-llm",
    )
    runner = EvalRunner(
        eval_repo,
        ret_svc,
        clock=lambda: datetime(2026, 12, 9, 0, 0, tzinfo=UTC),
    )
    summary = await runner.run_full_eval(
        dataset,
        cfg,
        query_service=query_svc,
        judge_llm=FakeLLM(responder=_judge_responder),
        collection_name=col.name,
    )
    am = summary.metrics.answer_metrics
    assert am is not None
    assert am.error_count == 1
    assert am.false_abstain_rate == pytest.approx(0.0)
    assert summary.results[0].error_type == "TimeoutError"
    assert summary.results[0].abstained is False
    assert summary.results[0].abstention_correct is None
    assert any(
        r.judge_rationale and "FaithfulnessJudgeError" in r.judge_rationale for r in summary.results
    )
    oos = [r for r in summary.results if not r.answerable]
    assert all(r.abstain_reason == AbstainReason.OUT_OF_SCOPE.value for r in oos)
