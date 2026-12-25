"""Run retrieval evaluation experiments (`make eval-smoke` or full Postgres/Qdrant)."""

from __future__ import annotations

import asyncio
import importlib
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

import typer
from qdrant_client import AsyncQdrantClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from groundrag.agent.policies import AgentPolicy  # noqa: E402
from groundrag.config import Settings  # noqa: E402
from groundrag.db.session import create_engine, create_session_factory  # noqa: E402
from groundrag.embeddings.base import (  # noqa: E402
    Embedder,
    FakeEmbedder,
    FakeSparseEmbedder,
    SparseEmbedder,
    collection_name_for,
)
from groundrag.embeddings.sparse import FastEmbedSparseEmbedder  # noqa: E402
from groundrag.embeddings.st_embedder import SentenceTransformerEmbedder  # noqa: E402
from groundrag.evaluation.answer_metrics import CorrectnessJudgeOutput  # noqa: E402
from groundrag.evaluation.dataset import load_eval_dataset, load_experiment_config  # noqa: E402
from groundrag.evaluation.faithfulness import (  # noqa: E402
    ClaimSupportItem,
    FaithfulnessJudgeOutput,
)
from groundrag.evaluation.runner import EvalRunner  # noqa: E402
from groundrag.ingestion.pipeline import compute_chunking_config_hash  # noqa: E402
from groundrag.llm.base import LLMParams  # noqa: E402
from groundrag.llm.factory import build_llm_client, parse_extra_body_json  # noqa: E402
from groundrag.llm.fake import FakeLLM  # noqa: E402
from groundrag.logging import configure_logging  # noqa: E402
from groundrag.repositories.agent_repo import SqlAlchemyAgentRepository  # noqa: E402
from groundrag.repositories.eval_repo import SqlAlchemyEvalRepository  # noqa: E402
from groundrag.repositories.index_repo import SqlAlchemyIndexRepository  # noqa: E402
from groundrag.repositories.ingestion_repo import SqlAlchemyIngestionRepository  # noqa: E402
from groundrag.retrieval.dense import DenseRetriever  # noqa: E402
from groundrag.retrieval.hybrid import HybridRetriever  # noqa: E402
from groundrag.retrieval.qdrant_store import QdrantVectorStore  # noqa: E402
from groundrag.retrieval.rerank import CrossEncoderReranker, FakeReranker, Reranker  # noqa: E402
from groundrag.schemas.agent import (  # noqa: E402
    ClassifyOutput,
    DraftCitation,
    GenerateOutput,
    GradeEvidenceOutput,
    QueryClass,
)
from groundrag.schemas.ingestion import IngestRequest  # noqa: E402
from groundrag.services.indexing_service import IndexingService  # noqa: E402
from groundrag.services.ingestion_service import IngestionService  # noqa: E402
from groundrag.services.query_service import QueryService  # noqa: E402
from groundrag.services.retrieval_service import RetrievalService  # noqa: E402

if TYPE_CHECKING:
    from pydantic import BaseModel

    from groundrag.schemas.eval import (
        EvalExperimentConfig,
        EvalRunSummary,
        LoadedEvalDataset,
    )

app = typer.Typer(add_completion=False)


def _build_sparse(cfg: EvalExperimentConfig, *, use_fakes: bool) -> SparseEmbedder | None:
    if cfg.sparse_model is None:
        return None
    if use_fakes or cfg.sparse_model == "fake":
        return FakeSparseEmbedder()
    return FastEmbedSparseEmbedder(cfg.sparse_model)


def _build_reranker(cfg: EvalExperimentConfig, *, use_fakes: bool) -> Reranker | None:
    if not cfg.rerank:
        return None
    if use_fakes or cfg.reranker_model == "fake":
        return FakeReranker()
    return CrossEncoderReranker(cfg.reranker_model or "BAAI/bge-reranker-base")


_PASSAGE_RE = re.compile(r'<passage[^>]*chunk_id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.DOTALL)


def _fake_eval_responder(_system: str, user: str, schema: type[BaseModel]) -> BaseModel:
    out: BaseModel | None = None
    if schema is ClassifyOutput:
        lower = user.lower()
        qclass = (
            QueryClass.OUT_OF_SCOPE
            if ("redis" in lower or "mysql" in lower)
            else QueryClass.FACTUAL
        )
        out = ClassifyOutput(query_class=qclass)
    elif schema is GradeEvidenceOutput:
        out = GradeEvidenceOutput(sufficient=True)
    elif schema is GenerateOutput:
        match = _PASSAGE_RE.search(user)
        if match is None:
            out = GenerateOutput(answer="No evidence.", citations=())
        else:
            cid = UUID(match.group(1))
            quote = " ".join(match.group(2).split()[:6])
            out = GenerateOutput(
                answer=f"Based on the documentation: {quote} [1].",
                citations=(DraftCitation(marker=1, chunk_id=cid, quote=quote),),
            )
    elif schema is FaithfulnessJudgeOutput:
        out = FaithfulnessJudgeOutput(
            claims=(ClaimSupportItem(claim="Supported claim.", supported=True),)
        )
    elif schema is CorrectnessJudgeOutput:
        out = CorrectnessJudgeOutput(correct=True, rationale="Matches reference.")
    return out if out is not None else schema.model_validate({})


async def _run_with_fakes(
    cfg: EvalExperimentConfig,
    dataset: LoadedEvalDataset,
    *,
    full: bool = False,
) -> EvalRunSummary:
    fakes_mod = importlib.import_module("tests.fakes")
    ing_repo = fakes_mod.InMemoryIngestionRepository()
    idx_repo = fakes_mod.InMemoryIndexRepository(ing_repo)
    eval_repo = fakes_mod.InMemoryEvalRepository(ing_repo)
    embedder = FakeEmbedder(dim=64)
    sparse_embedder = _build_sparse(cfg, use_fakes=True)
    reranker = _build_reranker(cfg, use_fakes=True)
    store = fakes_mod.InMemoryVectorStore()

    await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
        IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
    )
    col = await IndexingService(
        idx_repo,
        embedder,
        store,
        sparse_embedder=sparse_embedder,
    ).index_corpus(cfg.corpus, cfg.chunking)
    dense_ret = DenseRetriever(embedder, store, reranker=reranker)
    hybrid_ret = (
        HybridRetriever(embedder, sparse_embedder, store, reranker=reranker)
        if sparse_embedder is not None
        else None
    )
    retrieval_svc = RetrievalService(
        idx_repo,
        dense_ret,
        hybrid_retriever=hybrid_ret,
        default_dense_model=embedder.name,
    )
    runner = EvalRunner(
        eval_repo,
        retrieval_svc,
        clock=lambda: datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
    )
    if not full:
        return await runner.run_retrieval_eval(dataset, cfg, collection_name=col.name)

    fake_llm = FakeLLM(responder=_fake_eval_responder)
    policy = AgentPolicy(
        min_score_threshold=cfg.min_score_threshold,
        min_chunks_for_evidence=cfg.min_chunks_for_evidence,
    )
    query_svc = QueryService(
        agent_repo=fakes_mod.InMemoryAgentRepository(),
        index_repo=idx_repo,
        llm=fake_llm,
        dense_retriever=dense_ret,
        hybrid_retriever=hybrid_ret,
        default_dense_model=embedder.name,
        llm_model="fake-llm",
        policy=policy,
    )
    return await runner.run_full_eval(
        dataset,
        cfg,
        query_service=query_svc,
        judge_llm=fake_llm,
        collection_name=col.name,
        is_fake_smoke=True,
    )


async def _run_with_real_infra(
    cfg: EvalExperimentConfig,
    dataset: LoadedEvalDataset,
    settings: Settings,
    *,
    full: bool = False,
) -> EvalRunSummary:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url,
        timeout=int(max(1.0, settings.health_check_timeout_s)),
        check_compatibility=False,
    )
    use_fakes = cfg.dense_model == "fake"
    embedder: Embedder = (
        FakeEmbedder() if use_fakes else SentenceTransformerEmbedder(cfg.dense_model)
    )
    sparse_embedder = _build_sparse(cfg, use_fakes=use_fakes)
    reranker = _build_reranker(cfg, use_fakes=use_fakes)
    vector_store = QdrantVectorStore(qdrant_client)
    try:
        async with session_factory() as session:
            ing_repo = SqlAlchemyIngestionRepository(session)
            idx_repo = SqlAlchemyIndexRepository(session)
            eval_repo = SqlAlchemyEvalRepository(session)

            await IngestionService(ing_repo, corpora_root=Path(cfg.corpora_dir)).ingest_corpus(
                IngestRequest(corpus=cfg.corpus, chunking=cfg.chunking)
            )
            cfg_hash = compute_chunking_config_hash(cfg.chunking)
            expected_col_name = collection_name_for(
                cfg_hash,
                embedder.name,
                sparse_embedder.name if sparse_embedder is not None else None,
            )
            col = await idx_repo.get_ready_collection(collection_name=expected_col_name)
            if col is None:
                col = await IndexingService(
                    idx_repo,
                    embedder,
                    vector_store,
                    sparse_embedder=sparse_embedder,
                ).index_corpus(
                    cfg.corpus,
                    cfg.chunking,
                )
            dense_ret = DenseRetriever(embedder, vector_store, reranker=reranker)
            hybrid_ret = (
                HybridRetriever(embedder, sparse_embedder, vector_store, reranker=reranker)
                if sparse_embedder is not None
                else None
            )
            retrieval_svc = RetrievalService(
                idx_repo,
                dense_ret,
                hybrid_retriever=hybrid_ret,
                default_dense_model=embedder.name,
            )
            runner = EvalRunner(eval_repo, retrieval_svc)
            if not full:
                summary = await runner.run_retrieval_eval(
                    dataset,
                    cfg,
                    collection_name=col.name,
                )
            else:
                gen_llm = build_llm_client(
                    settings.llm_provider,
                    base_url=settings.llm_base_url,
                    api_key=settings.llm_api_key,
                    model=settings.llm_model,
                    max_attempts=settings.llm_http_max_attempts,
                    extra_body=parse_extra_body_json(settings.llm_extra_body_json),
                )
                judge_llm = build_llm_client(
                    settings.judge_provider,
                    base_url=settings.judge_base_url,
                    api_key=settings.judge_api_key,
                    model=settings.judge_model,
                    max_attempts=settings.llm_http_max_attempts,
                )
                policy = AgentPolicy(
                    min_score_threshold=cfg.min_score_threshold,
                    min_chunks_for_evidence=cfg.min_chunks_for_evidence,
                )
                query_svc = QueryService(
                    agent_repo=SqlAlchemyAgentRepository(session),
                    index_repo=idx_repo,
                    llm=gen_llm,
                    dense_retriever=dense_ret,
                    hybrid_retriever=hybrid_ret,
                    default_dense_model=embedder.name,
                    llm_model=settings.llm_model,
                    policy=policy,
                    entailment_check=settings.citation_entailment_check,
                    verifier_llm=(judge_llm if settings.citation_entailment_check else None),
                    llm_params=LLMParams(
                        model=settings.llm_model,
                        max_tokens=settings.llm_max_tokens,
                        timeout_s=settings.llm_timeout_s,
                    ),
                    verifier_llm_params=LLMParams(
                        temperature=0.0,
                        max_tokens=settings.verifier_max_tokens,
                        timeout_s=settings.llm_timeout_s,
                    ),
                )
                summary = await runner.run_full_eval(
                    dataset,
                    cfg,
                    query_service=query_svc,
                    judge_llm=judge_llm,
                    judge_params=LLMParams(
                        temperature=0.0,
                        max_tokens=settings.verifier_max_tokens,
                        timeout_s=settings.llm_timeout_s,
                    ),
                    collection_name=col.name,
                )
            await session.commit()
            return summary
    finally:
        await qdrant_client.close()
        await engine.dispose()


@app.command()
def main(
    experiment: Annotated[Path, typer.Option("--experiment", help="Path to experiment YAML")],
    fakes: Annotated[bool, typer.Option("--fakes", help="Run in-memory with FakeEmbedder")] = False,
    full: Annotated[
        bool,
        typer.Option("--full", help="Run full-pipeline agent + answer-quality evaluation"),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional JSON output path"),
    ] = None,
) -> None:
    """Execute an evaluation experiment and output the persisted summary JSON."""
    settings = Settings()
    configure_logging(
        log_level=settings.log_level,
        environment=settings.environment,
        stream=sys.stderr,
    )
    cfg = load_experiment_config(experiment)
    dataset = load_eval_dataset(
        Path(cfg.dataset_path),
        name=cfg.dataset_name,
        version=cfg.dataset_version,
    )
    if fakes:
        typer.echo(
            "WARNING: --fakes runs pipeline smoke checks only; judge quality metrics are skipped.",
            err=True,
        )
    summary = (
        asyncio.run(_run_with_fakes(cfg, dataset, full=full))
        if fakes
        else asyncio.run(_run_with_real_infra(cfg, dataset, settings, full=full))
    )
    rendered = summary.model_dump_json(indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    typer.echo(rendered)


if __name__ == "__main__":
    app()
