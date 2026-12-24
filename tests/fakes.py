"""In-memory test fakes for repositories and services."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from groundrag.errors import ConflictError, NotFoundError
from groundrag.ingestion.dedupe import DedupeCandidate
from groundrag.retrieval.hybrid import reciprocal_rank_fusion
from groundrag.schemas.agent import (
    AgentRunDetailResponse,
    AgentRunStatus,
    AgentRunTraceResponse,
    AgentStepDTO,
    AnswerPayload,
    ApprovalStatus,
    CitationTraceDTO,
    QueryClass,
    RetrievedPassageTraceDTO,
    ToolCallTraceDTO,
)
from groundrag.schemas.eval import (
    EvalAggregateMetrics,
    EvalResultRecord,
    EvalRunDetailResponse,
    EvalRunStatus,
    LoadedEvalDataset,
    StoredEvalRunRow,
)
from groundrag.schemas.ingestion import (
    ChunkDraft,
    ChunkingConfigDTO,
    ChunkResponse,
    CorpusManifest,
    DocType,
    DocumentDetail,
    DocumentListResponse,
    DocumentSummary,
    IngestionCounts,
    IngestionErrorDTO,
    IngestionJobResponse,
    IngestStatus,
    JobStatus,
    ParsedDocument,
)
from groundrag.schemas.retrieval import (
    ChunkForIndexing,
    CollectionStatus,
    IndexCollectionDTO,
    RetrievalFilters,
    RetrievalStage,
    RetrievedChunk,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from groundrag.agent.state import PassageRecord, StepRecord, ToolCallRecord
    from groundrag.embeddings.base import SparseVector
    from groundrag.retrieval.base import ChunkVectorPoint


@dataclass
class _StoredCorpus:
    id: UUID
    manifest: CorpusManifest
    manifest_hash: str


@dataclass
class _StoredDoc:
    id: UUID
    corpus_id: UUID
    source_uri: str
    title: str
    doc_type: DocType
    content_hash: str
    language: str
    author: str | None
    published_at: date | None
    fetched_at: datetime
    version_label: str | None
    metadata: dict[str, object]
    ingest_status: IngestStatus
    created_at: datetime


@dataclass
class _StoredChunk:
    id: UUID
    document_id: UUID
    chunking_config_id: UUID
    chunk_index: int
    text: str
    text_hash: str
    token_count: int
    section_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    char_start: int
    char_end: int
    is_duplicate_of: UUID | None = None


@dataclass
class _StoredJob:
    id: UUID
    corpus_id: UUID
    status: JobStatus
    params: dict[str, object]
    counts: IngestionCounts
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    errors: list[IngestionErrorDTO] = field(default_factory=list)


class InMemoryIngestionRepository:
    """In-memory implementation of `IngestionRepository` for unit tests."""

    def __init__(self) -> None:
        self.corpora: dict[str, _StoredCorpus] = {}
        self.chunking_configs: dict[str, UUID] = {}
        self.documents: dict[UUID, _StoredDoc] = {}
        self.chunks: dict[UUID, _StoredChunk] = {}
        self.jobs: dict[UUID, _StoredJob] = {}

    async def upsert_corpus(self, manifest: CorpusManifest, manifest_hash: str) -> UUID:
        existing = self.corpora.get(manifest.name)
        if existing is not None:
            existing.manifest = manifest
            existing.manifest_hash = manifest_hash
            return existing.id
        cid = uuid4()
        self.corpora[manifest.name] = _StoredCorpus(
            id=cid,
            manifest=manifest,
            manifest_hash=manifest_hash,
        )
        return cid

    async def get_or_create_chunking_config(
        self,
        cfg: ChunkingConfigDTO,
        config_hash: str,
    ) -> UUID:
        existing = self.chunking_configs.get(config_hash)
        if existing is not None:
            return existing
        cid = uuid4()
        self.chunking_configs[config_hash] = cid
        return cid

    async def create_job(
        self,
        corpus_id: UUID,
        params: dict[str, object],
        started_at: datetime,
    ) -> UUID:
        jid = uuid4()
        self.jobs[jid] = _StoredJob(
            id=jid,
            corpus_id=corpus_id,
            status=JobStatus.QUEUED,
            params=params,
            counts=IngestionCounts(),
            started_at=started_at,
        )
        return jid

    async def mark_job_running(self, job_id: UUID) -> None:
        self.jobs[job_id].status = JobStatus.RUNNING

    async def complete_job(
        self,
        job_id: UUID,
        *,
        status: JobStatus,
        counts: IngestionCounts,
        finished_at: datetime,
        error: str | None = None,
    ) -> None:
        job = self.jobs[job_id]
        job.status = status
        job.counts = counts
        job.finished_at = finished_at
        job.error = error

    async def add_job_error(
        self,
        job_id: UUID,
        *,
        source_uri: str,
        stage: str,
        message: str,
        created_at: datetime,
    ) -> None:
        self.jobs[job_id].errors.append(
            IngestionErrorDTO(
                id=uuid4(),
                source_uri=source_uri,
                stage=stage,
                message=message,
                created_at=created_at,
            )
        )

    async def document_exists_by_hash(self, corpus_id: UUID, content_hash: str) -> UUID | None:
        for doc in self.documents.values():
            if doc.corpus_id == corpus_id and doc.content_hash == content_hash:
                return doc.id
        return None

    async def has_chunks_for_config(self, document_id: UUID, chunking_config_id: UUID) -> bool:
        return any(
            c.document_id == document_id and c.chunking_config_id == chunking_config_id
            for c in self.chunks.values()
        )

    async def create_document_with_chunks(
        self,
        *,
        corpus_id: UUID,
        chunking_config_id: UUID,
        doc: ParsedDocument,
        drafts: Sequence[ChunkDraft],
        fetched_at: datetime,
    ) -> UUID:
        doc_id = uuid4()
        self.documents[doc_id] = _StoredDoc(
            id=doc_id,
            corpus_id=corpus_id,
            source_uri=doc.source_uri,
            title=doc.title,
            doc_type=doc.doc_type,
            content_hash=doc.content_hash,
            language=doc.language,
            author=doc.author,
            published_at=doc.published_at,
            fetched_at=fetched_at,
            version_label=doc.version_label,
            metadata=dict(doc.metadata),
            ingest_status=IngestStatus.PARSED,
            created_at=datetime.now(tz=UTC),
        )
        await self.create_chunks_for_document(
            document_id=doc_id,
            chunking_config_id=chunking_config_id,
            drafts=drafts,
        )
        return doc_id

    async def create_chunks_for_document(
        self,
        *,
        document_id: UUID,
        chunking_config_id: UUID,
        drafts: Sequence[ChunkDraft],
    ) -> None:
        for d in drafts:
            cid = uuid4()
            self.chunks[cid] = _StoredChunk(
                id=cid,
                document_id=document_id,
                chunking_config_id=chunking_config_id,
                chunk_index=d.chunk_index,
                text=d.text,
                text_hash=d.text_hash,
                token_count=d.token_count,
                section_path=d.section_path,
                page_start=d.page_start,
                page_end=d.page_end,
                char_start=d.char_start,
                char_end=d.char_end,
            )

    async def list_corpus_dedupe_candidates(
        self,
        corpus_id: UUID,
        chunking_config_id: UUID,
    ) -> list[DedupeCandidate]:
        rows = [
            (self.documents[c.document_id].source_uri, c)
            for c in self.chunks.values()
            if self.documents[c.document_id].corpus_id == corpus_id
            and c.chunking_config_id == chunking_config_id
        ]
        rows.sort(key=lambda pair: (pair[0], pair[1].chunk_index))
        return [DedupeCandidate(chunk_id=c.id, text=c.text, text_hash=c.text_hash) for _, c in rows]

    async def update_chunk_duplicates(self, mapping: Mapping[UUID, UUID]) -> int:
        updated = 0
        for cid, canon_id in mapping.items():
            chunk = self.chunks.get(cid)
            if chunk is not None and chunk.is_duplicate_of is None:
                chunk.is_duplicate_of = canon_id
                updated += 1
        return updated

    async def get_job(self, job_id: UUID) -> IngestionJobResponse | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        return IngestionJobResponse(
            id=job.id,
            corpus_id=job.corpus_id,
            status=job.status,
            counts=job.counts,
            error=job.error,
            started_at=job.started_at,
            finished_at=job.finished_at,
            errors=tuple(job.errors),
        )

    async def list_documents(
        self,
        *,
        cursor: str | None,
        limit: int,
        corpus_name: str | None = None,
    ) -> DocumentListResponse:
        docs = sorted(
            self.documents.values(),
            key=lambda d: (d.created_at, str(d.id)),
            reverse=True,
        )
        if corpus_name is not None:
            corpus = self.corpora.get(corpus_name)
            docs = [d for d in docs if corpus is not None and d.corpus_id == corpus.id]
        start = int(cursor) if cursor is not None and cursor.isdigit() else 0
        page = docs[start : start + limit]
        next_cursor = str(start + limit) if start + limit < len(docs) else None
        items = tuple(
            DocumentSummary(
                id=d.id,
                corpus_id=d.corpus_id,
                source_uri=d.source_uri,
                title=d.title,
                doc_type=d.doc_type,
                content_hash=d.content_hash,
                language=d.language,
                version_label=d.version_label,
                ingest_status=d.ingest_status,
                fetched_at=d.fetched_at,
            )
            for d in page
        )
        return DocumentListResponse(items=items, next_cursor=next_cursor)

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        d = self.documents.get(document_id)
        if d is None:
            return None
        chunk_count = sum(1 for c in self.chunks.values() if c.document_id == document_id)
        return DocumentDetail(
            id=d.id,
            corpus_id=d.corpus_id,
            source_uri=d.source_uri,
            title=d.title,
            doc_type=d.doc_type,
            content_hash=d.content_hash,
            language=d.language,
            version_label=d.version_label,
            ingest_status=d.ingest_status,
            fetched_at=d.fetched_at,
            author=d.author,
            published_at=d.published_at,
            metadata=d.metadata,
            chunk_count=chunk_count,
        )

    async def get_chunk(self, chunk_id: UUID) -> ChunkResponse | None:
        c = self.chunks.get(chunk_id)
        if c is None:
            return None
        doc = self.documents[c.document_id]
        return ChunkResponse(
            id=c.id,
            document_id=c.document_id,
            source_uri=doc.source_uri,
            document_title=doc.title,
            chunk_index=c.chunk_index,
            text=c.text,
            token_count=c.token_count,
            section_path=c.section_path,
            page_start=c.page_start,
            page_end=c.page_end,
            char_start=c.char_start,
            char_end=c.char_end,
            is_duplicate_of=c.is_duplicate_of,
        )


class InMemoryIndexRepository:
    """In-memory implementation of `IndexRepository` for unit tests."""

    def __init__(self, ingestion_repo: InMemoryIngestionRepository) -> None:
        self._ing = ingestion_repo
        self.collections: dict[str, IndexCollectionDTO] = {}

    async def get_chunking_config_id(self, config_hash: str) -> UUID | None:
        return self._ing.chunking_configs.get(config_hash)

    async def list_indexable_chunks(
        self,
        corpus_name: str | None,
        chunking_config_id: UUID,
    ) -> list[ChunkForIndexing]:
        corpus_by_id = {c.id: c.manifest.name for c in self._ing.corpora.values()}
        rows: list[ChunkForIndexing] = []
        for chunk in self._ing.chunks.values():
            if chunk.chunking_config_id != chunking_config_id or chunk.is_duplicate_of is not None:
                continue
            doc = self._ing.documents[chunk.document_id]
            c_name = corpus_by_id[doc.corpus_id]
            if corpus_name is not None and c_name != corpus_name:
                continue
            rows.append(
                ChunkForIndexing(
                    chunk_id=chunk.id,
                    document_id=doc.id,
                    corpus=c_name,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    source_uri=doc.source_uri,
                    text=chunk.text,
                    section_path=chunk.section_path,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    published_at=doc.published_at,
                    version_label=doc.version_label,
                )
            )
        rows.sort(key=lambda r: (r.corpus, r.source_uri, str(r.chunk_id)))
        return rows

    async def upsert_index_collection(
        self,
        *,
        name: str,
        chunking_config_id: UUID,
        dense_model: str,
        dense_dim: int,
        sparse_model: str | None,
        chunk_count: int,
        status: CollectionStatus,
        built_at: datetime,
    ) -> IndexCollectionDTO:
        existing = self.collections.get(name)
        dto = IndexCollectionDTO(
            id=existing.id if existing is not None else uuid4(),
            name=name,
            chunking_config_id=chunking_config_id,
            dense_model=dense_model,
            dense_dim=dense_dim,
            sparse_model=sparse_model,
            chunk_count=chunk_count,
            built_at=built_at,
            status=status,
        )
        self.collections[name] = dto
        return dto

    async def mark_documents_indexed(self, document_ids: Sequence[UUID]) -> None:
        for doc_id in document_ids:
            if doc_id in self._ing.documents:
                self._ing.documents[doc_id].ingest_status = IngestStatus.INDEXED

    async def get_ready_collection(
        self,
        *,
        collection_name: str | None = None,
        dense_model: str | None = None,
        require_sparse: bool = False,
    ) -> IndexCollectionDTO | None:
        ready = [c for c in self.collections.values() if c.status == CollectionStatus.READY]
        if collection_name is not None:
            return next((c for c in ready if c.name == collection_name), None)
        if dense_model is not None:
            ready = [c for c in ready if c.dense_model == dense_model]
        if require_sparse:
            ready = [c for c in ready if c.sparse_model is not None]
        if not ready:
            return None
        ready.sort(key=lambda c: c.built_at, reverse=True)
        return ready[0]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _matches_filters(pt: ChunkVectorPoint, filters: RetrievalFilters) -> bool:
    checks: list[bool] = []
    if filters.corpus:
        checks.append(pt.corpus in filters.corpus)
    if filters.doc_type:
        checks.append(pt.doc_type in filters.doc_type)
    if filters.version_label:
        checks.append(pt.version_label in filters.version_label)
    if filters.section_path:
        prefix = filters.section_path.strip()
        prefixes = [" > ".join(pt.section_path[:i]) for i in range(1, len(pt.section_path) + 1)]
        checks.append(prefix in prefixes)
    if filters.published_at:
        pub = pt.published_at
        gte, lte = filters.published_at.gte, filters.published_at.lte
        gte_ok = gte is None or (pub is not None and pub >= gte)
        lte_ok = lte is None or (pub is not None and pub <= lte)
        checks.append(gte_ok and lte_ok)
    return all(checks)


def _sparse_dot(a: SparseVector, b: SparseVector | None) -> float:
    if b is None or not a.indices or not b.indices:
        return 0.0
    b_map = dict(zip(b.indices, b.values, strict=True))
    return sum(val * b_map.get(idx, 0.0) for idx, val in zip(a.indices, a.values, strict=True))


class InMemoryVectorStore:
    """In-memory VectorStore fake supporting dense, hybrid RRF search, filters, and rebuild."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[UUID, ChunkVectorPoint]] = {}

    async def ensure_collection(
        self,
        collection_name: str,
        dim: int,
        *,
        sparse: bool = False,
        recreate: bool = False,
    ) -> None:
        del dim, sparse
        if recreate or collection_name not in self.collections:
            self.collections[collection_name] = {}

    async def upsert_chunks(
        self,
        collection_name: str,
        points: Sequence[ChunkVectorPoint],
        *,
        batch_size: int = 64,
    ) -> int:
        del batch_size
        col = self.collections.setdefault(collection_name, {})
        for pt in points:
            col[pt.chunk_id] = pt
        return len(points)

    async def search_dense(
        self,
        collection_name: str,
        query_vector: list[float],
        *,
        top_k: int,
        filters: RetrievalFilters,
        dense_vector_name: str | None = None,
    ) -> list[RetrievedChunk]:
        del dense_vector_name
        col = self.collections.get(collection_name, {})
        scored = [
            (_cosine(query_vector, pt.vector), pt)
            for pt in col.values()
            if _matches_filters(pt, filters)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=pt.chunk_id,
                document_id=pt.document_id,
                score=score,
                rank=idx,
                stage=RetrievalStage.DENSE,
                text=pt.text,
                document_title=pt.title,
                section_path=pt.section_path,
                source_uri=pt.source_uri,
                page_start=pt.page_start,
                page_end=pt.page_end,
            )
            for idx, (score, pt) in enumerate(scored[:top_k], start=1)
        ]

    async def search_hybrid(
        self,
        collection_name: str,
        dense_vector: list[float],
        sparse_vector: SparseVector,
        *,
        top_k: int,
        k_prefetch: int,
        filters: RetrievalFilters,
    ) -> list[RetrievedChunk]:
        dense_hits = await self.search_dense(
            collection_name,
            dense_vector,
            top_k=k_prefetch,
            filters=filters,
        )
        col = self.collections.get(collection_name, {})
        sparse_scored = [
            (_sparse_dot(sparse_vector, pt.sparse_vector), pt)
            for pt in col.values()
            if _matches_filters(pt, filters)
        ]
        sparse_scored.sort(key=lambda pair: pair[0], reverse=True)
        sparse_hits = [
            RetrievedChunk(
                chunk_id=pt.chunk_id,
                document_id=pt.document_id,
                score=score,
                rank=idx,
                stage=RetrievalStage.SPARSE,
                text=pt.text,
                document_title=pt.title,
                section_path=pt.section_path,
                source_uri=pt.source_uri,
                page_start=pt.page_start,
                page_end=pt.page_end,
            )
            for idx, (score, pt) in enumerate(sparse_scored[:k_prefetch], start=1)
            if score > 0.0
        ]
        return reciprocal_rank_fusion([dense_hits, sparse_hits], top_k=top_k)


class InMemoryEvalRepository:
    """In-memory implementation of `EvalRepository` for smoke evals and unit tests."""

    def __init__(self, ingestion_repo: InMemoryIngestionRepository) -> None:
        self._ing = ingestion_repo
        self.datasets: dict[tuple[str, str], tuple[UUID, dict[str, UUID]]] = {}
        self.runs: dict[UUID, dict[str, object]] = {}
        self.results: dict[UUID, list[EvalResultRecord]] = {}

    async def upsert_dataset(self, dataset: LoadedEvalDataset) -> tuple[UUID, dict[str, UUID]]:
        key = (dataset.name, dataset.version)
        existing = self.datasets.get(key)
        if existing is not None:
            return existing
        ds_id = uuid4()
        qmap = {q.qid: uuid4() for q in dataset.questions}
        self.datasets[key] = (ds_id, qmap)
        return ds_id, qmap

    async def get_chunk_spans(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, tuple[str, int, int]]:
        spans: dict[UUID, tuple[str, int, int]] = {}
        for cid in chunk_ids:
            chunk = self._ing.chunks.get(cid)
            if chunk is None:
                continue
            doc = self._ing.documents[chunk.document_id]
            spans[cid] = (doc.source_uri, chunk.char_start, chunk.char_end)
        return spans

    async def get_chunk_texts(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, str]:
        return {cid: self._ing.chunks[cid].text for cid in chunk_ids if cid in self._ing.chunks}

    async def create_eval_run(
        self,
        *,
        dataset_id: UUID,
        experiment_name: str,
        config: dict[str, object],
        git_sha: str,
        started_at: datetime,
    ) -> UUID:
        rid = uuid4()
        self.runs[rid] = {
            "dataset_id": dataset_id,
            "experiment_name": experiment_name,
            "config": config,
            "git_sha": git_sha,
            "started_at": started_at,
            "status": EvalRunStatus.RUNNING,
        }
        return rid

    async def save_eval_results(
        self,
        eval_run_id: UUID,
        results: Sequence[EvalResultRecord],
    ) -> None:
        self.results[eval_run_id] = list(results)

    async def complete_eval_run(
        self,
        eval_run_id: UUID,
        *,
        status: EvalRunStatus,
        metrics: EvalAggregateMetrics,
        finished_at: datetime,
    ) -> None:
        self.runs[eval_run_id]["status"] = status
        self.runs[eval_run_id]["metrics"] = metrics
        self.runs[eval_run_id]["finished_at"] = finished_at

    async def fail_eval_run(self, eval_run_id: UUID, *, finished_at: datetime) -> None:
        self.runs[eval_run_id]["status"] = EvalRunStatus.FAILED
        self.runs[eval_run_id]["finished_at"] = finished_at

    async def get_eval_run(self, eval_run_id: UUID) -> EvalRunDetailResponse | None:
        data = self.runs.get(eval_run_id)
        if data is None:
            return None
        ds_id = data["dataset_id"]
        if not isinstance(ds_id, UUID):
            return None
        ds_lookup = {did: (name, ver) for (name, ver), (did, _) in self.datasets.items()}
        if ds_id not in ds_lookup:
            return None
        ds_name, ds_ver = ds_lookup[ds_id]
        raw_metrics = data.get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, EvalAggregateMetrics) else None
        raw_status = data["status"]
        status = (
            raw_status if isinstance(raw_status, EvalRunStatus) else EvalRunStatus(str(raw_status))
        )
        return EvalRunDetailResponse(
            run_id=eval_run_id,
            dataset_id=ds_id,
            experiment_name=str(data["experiment_name"]),
            dataset_name=ds_name,
            dataset_version=ds_ver,
            git_sha=str(data["git_sha"]),
            status=status,
            config=dict(data["config"]) if isinstance(data["config"], dict) else {},
            metrics=metrics,
            started_at=cast("datetime", data["started_at"]),
            finished_at=cast("datetime | None", data.get("finished_at")),
        )

    async def list_completed_runs(
        self,
        *,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
    ) -> list[StoredEvalRunRow]:
        out: list[StoredEvalRunRow] = []
        ds_lookup = {ds_id: (name, ver) for (name, ver), (ds_id, _) in self.datasets.items()}
        for run_id, data in self.runs.items():
            if data.get("status") != EvalRunStatus.COMPLETED:
                continue
            ds_id = data["dataset_id"]
            if not isinstance(ds_id, UUID) or ds_id not in ds_lookup:
                continue
            ds_name, ds_ver = ds_lookup[ds_id]
            if dataset_name is not None and ds_name != dataset_name:
                continue
            if dataset_version is not None and ds_ver != dataset_version:
                continue
            metrics = data["metrics"]
            if not isinstance(metrics, EvalAggregateMetrics):
                continue
            out.append(
                StoredEvalRunRow(
                    run_id=run_id,
                    experiment_name=str(data["experiment_name"]),
                    dataset_name=ds_name,
                    dataset_version=ds_ver,
                    git_sha=str(data["git_sha"]),
                    config=dict(data["config"]) if isinstance(data["config"], dict) else {},
                    metrics=metrics,
                    started_at=cast("datetime", data["started_at"]),
                    finished_at=cast("datetime | None", data.get("finished_at")),
                )
            )
        return out


class InMemoryAgentRepository:
    """In-memory `AgentRepository` for unit and smoke tests."""

    def __init__(self, *, existing_conversations: set[UUID] | None = None) -> None:
        self.conversations = existing_conversations or set()
        self.runs: dict[UUID, AgentRunDetailResponse] = {}
        self.traces: dict[UUID, AgentRunTraceResponse] = {}
        self.tool_call_runs: dict[UUID, UUID] = {}

    async def verify_conversation_exists(self, conversation_id: UUID) -> None:
        if conversation_id not in self.conversations:
            raise NotFoundError(f"Conversation '{conversation_id}' not found.")

    async def save_run_with_trace(
        self,
        *,
        run_id: UUID,
        conversation_id: UUID | None,
        query: str,
        query_class: QueryClass,
        status: AgentRunStatus,
        answer: AnswerPayload,
        retrieval_config: dict[str, object],
        agent_policy: dict[str, object],
        model: str,
        prompt_versions: dict[str, str],
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        git_sha: str,
        steps: Sequence[StepRecord],
        passages: Sequence[PassageRecord],
        citation_records: Sequence[dict[str, object]],
        tool_calls: Sequence[ToolCallRecord] = (),
        pending_tool_call: ToolCallRecord | None = None,
        error: str | None = None,
    ) -> None:
        now = datetime.now(tz=UTC)
        detail = AgentRunDetailResponse(
            id=run_id,
            conversation_id=conversation_id,
            query=query,
            query_class=query_class,
            status=status,
            answer=answer,
            retrieval_config=retrieval_config,
            agent_policy=agent_policy,
            model=model,
            prompt_versions=prompt_versions,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            trace_id=str(run_id),
            error=error,
            git_sha=git_sha,
            created_at=now,
        )
        all_tcs = list(tool_calls)
        if pending_tool_call is not None:
            all_tcs.append(pending_tool_call)
        for tc in all_tcs:
            self.tool_call_runs[tc.id] = run_id

        self.runs[run_id] = detail
        self.traces[run_id] = AgentRunTraceResponse(
            run=detail,
            steps=tuple(
                AgentStepDTO(
                    ordinal=s.ordinal,
                    node=s.node,
                    input=s.input,
                    output=s.output,
                    latency_ms=s.latency_ms,
                    error=s.error,
                    created_at=now,
                )
                for s in steps
            ),
            retrieved_passages=tuple(
                RetrievedPassageTraceDTO(
                    chunk_id=p.chunk_id,
                    rank=p.rank,
                    score=p.score,
                    stage=p.stage,
                    attempt=p.attempt,
                )
                for p in passages
            ),
            citations=tuple(
                CitationTraceDTO(
                    chunk_id=UUID(str(c["chunk_id"])) if c.get("chunk_id") is not None else None,
                    tool_call_id=(
                        UUID(str(c["tool_call_id"])) if c.get("tool_call_id") is not None else None
                    ),
                    ordinal=int(str(c["ordinal"])),
                    quote=str(c["quote"]),
                    claim_text=str(c.get("claim_text", "")),
                    validated=bool(c["validated"]),
                    validation_method=str(c["validation_method"]),
                )
                for c in citation_records
            ),
            tool_calls=tuple(
                ToolCallTraceDTO(
                    id=tc.id,
                    tool_name=tc.tool_name,
                    args=tc.args,
                    result=tc.result,
                    consequential=tc.consequential,
                    approval_status=tc.approval_status,
                    decided_by=tc.decided_by,
                    decided_at=now if tc.decided_by else None,
                    error=tc.error,
                )
                for tc in all_tcs
            ),
        )

    async def get_run(self, run_id: UUID) -> AgentRunDetailResponse | None:
        return self.runs.get(run_id)

    async def get_run_trace(self, run_id: UUID) -> AgentRunTraceResponse | None:
        return self.traces.get(run_id)

    async def get_tool_call(self, tool_call_id: UUID) -> tuple[ToolCallTraceDTO, UUID] | None:
        run_id = self.tool_call_runs.get(tool_call_id)
        if run_id is None:
            return None
        trace = self.traces[run_id]
        for tc in trace.tool_calls:
            if tc.id == tool_call_id:
                return tc, run_id
        return None

    async def record_approval_decision(
        self,
        tool_call_id: UUID,
        *,
        approved: bool,
        decided_by: str,
        decided_at: datetime,
    ) -> tuple[ToolCallTraceDTO, UUID]:
        found = await self.get_tool_call(tool_call_id)
        if found is None:
            raise NotFoundError(f"Tool call '{tool_call_id}' not found.")
        _tc, run_id = found
        trace = self.traces[run_id]
        updated_tcs: list[ToolCallTraceDTO] = []
        target: ToolCallTraceDTO | None = None
        for item in trace.tool_calls:
            if item.id == tool_call_id:
                if item.approval_status != ApprovalStatus.PENDING:
                    raise ConflictError("Tool call is not pending.")
                target = item.model_copy(
                    update={
                        "approval_status": (
                            ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
                        ),
                        "decided_by": decided_by,
                        "decided_at": decided_at,
                    }
                )
                updated_tcs.append(target)
            else:
                updated_tcs.append(item)
        self.traces[run_id] = trace.model_copy(update={"tool_calls": tuple(updated_tcs)})
        if target is None:  # pragma: no cover
            raise NotFoundError(f"Tool call '{tool_call_id}' not found.")
        return target, run_id

    async def update_run_resumed(
        self,
        *,
        run_id: UUID,
        status: AgentRunStatus,
        answer: AnswerPayload,
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        new_steps: Sequence[StepRecord],
        citation_records: Sequence[dict[str, object]],
        updated_tool_call: ToolCallRecord | None = None,
    ) -> None:
        now = datetime.now(tz=UTC)
        detail = self.runs[run_id].model_copy(
            update={
                "status": status,
                "answer": answer,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
            }
        )
        self.runs[run_id] = detail
        trace = self.traces[run_id]
        steps = list(trace.steps) + [
            AgentStepDTO(
                ordinal=s.ordinal,
                node=s.node,
                input=s.input,
                output=s.output,
                latency_ms=s.latency_ms,
                error=s.error,
                created_at=now,
            )
            for s in new_steps
        ]
        cits = list(trace.citations) + [
            CitationTraceDTO(
                chunk_id=UUID(str(c["chunk_id"])) if c.get("chunk_id") is not None else None,
                tool_call_id=(
                    UUID(str(c["tool_call_id"])) if c.get("tool_call_id") is not None else None
                ),
                ordinal=int(str(c["ordinal"])),
                quote=str(c["quote"]),
                claim_text=str(c.get("claim_text", "")),
                validated=bool(c["validated"]),
                validation_method=str(c["validation_method"]),
            )
            for c in citation_records
        ]
        tcs = list(trace.tool_calls)
        if updated_tool_call is not None:
            tcs = [
                tc.model_copy(
                    update={"result": updated_tool_call.result, "error": updated_tool_call.error}
                )
                if tc.id == updated_tool_call.id
                else tc
                for tc in tcs
            ]
        self.traces[run_id] = trace.model_copy(
            update={
                "run": detail,
                "steps": tuple(steps),
                "citations": tuple(cits),
                "tool_calls": tuple(tcs),
            }
        )

    async def get_daily_spend_usd(self, since: datetime) -> float:
        return sum(run.cost_usd for run in self.runs.values() if run.created_at >= since)
