# Verticite architecture

GroundRAG is the Python engine behind Verticite. This document records its original design baseline. For the implemented request paths, see the [system and agent diagrams](docs/diagrams/architecture.md), [API schemas](src/groundrag/schemas), and [API contract tests](tests/contract/test_openapi.py).

## 1. Purpose and scope

A retrieval-augmented assistant over a **curated, narrow document corpus** that:
1. ingests PDF/HTML/Markdown with provenance,
2. retrieves passages (dense, hybrid, optional rerank),
3. runs a **stateful agent workflow** (classify → retrieve → check evidence → answer → validate citations),
4. returns answers in a **strict cited format**, or **abstains / asks a follow-up** when evidence is insufficient,
5. calls **bounded tools** (calculator, structured document lookup) with validation and a human approval gate,
6. records **traces** and ships an **evaluation harness** (retrieval, faithfulness, citation, correctness, latency, cost).

**Reference corpus:** a subset of the *PostgreSQL 16 official documentation*
(indexes, query planning, transactions/MVCC, replication) — permissive license, verifiable ground
truth, stable structure. Swap by changing `corpora/<name>/corpus.yaml`; the code is domain-agnostic.

**Out of scope (v1):** multi-tenant auth, user accounts, streaming UI, fine-tuning, OCR for scanned
PDFs, multilingual, web crawling at scale.

**Honesty constraint:** every metric in docs/README/resume comes from `scripts/run_eval.py` output
stored in `eval_runs`. No hand-typed numbers.

## 2. System context

```
 corpora/<name>/raw/*.{pdf,html,md}
          │  groundrag ingest
          ▼
┌───────────────────── Ingestion pipeline ─────────────────────┐
│ discover → parse → clean → extract metadata → chunk → dedupe │
│          → embed (dense + sparse) → upsert                   │
└───────────────┬───────────────────────────────┬──────────────┘
                │ rows + provenance             │ vectors + payload
                ▼                               ▼
         ┌─────────────┐                 ┌─────────────┐
         │ PostgreSQL  │                 │   Qdrant    │
         └──────▲──────┘                 └──────▲──────┘
                │                               │
┌───────────────┴───────────────────────────────┴──────────────┐
│ FastAPI                                                      │
│  /query ─► LangGraph agent ─► Retriever ─► (Reranker)        │
│                │   │                                         │
│                │   └► Tools (calculator, doc_lookup, …)      │
│                │        └► approval gate (interrupt)         │
│                └► LLMClient (provider-agnostic)              │
│  Tracer (Langfuse optional / DB trace tables always)         │
└──────────────────────────────────────────────────────────────┘
          ▲
          │ HTTP                    offline:  eval harness ─► eval_runs / eval_results
        clients
```

## 3. Tech stack and rationale

| Concern | Choice | Why / rejected alternatives |
|---|---|---|
| Language | Python 3.12, `uv` | |
| API | FastAPI + Pydantic v2 | Typed contracts; OpenAPI |
| Agent orchestration | **LangGraph** (graph state machine, checkpointer, `interrupt` for approvals) | Explicit, testable control flow. Plain LangChain is used **only** for loaders/splitters if helpful — no opaque `AgentExecutor` chains |
| Relational store | PostgreSQL 16 + SQLAlchemy 2.0 async + Alembic | Provenance, traces, eval results, conversations; LangGraph Postgres checkpointer |
| Vector store | **Qdrant** (Docker) | Native dense+sparse vectors, payload filters, RRF fusion in one query. FAISS rejected for v1: no metadata filtering / hybrid out of the box |
| Dense embeddings | `sentence-transformers` — default `BAAI/bge-small-en-v1.5` (384-d), behind `Embedder` Protocol | Local, free, reproducible; swap-in for comparison experiments (e.g. `bge-base`, `all-MiniLM-L6-v2`, API embedder) |
| Sparse / lexical | Qdrant sparse vectors via `fastembed` (BM25/SPLADE-class) | Enables hybrid without a second engine |
| Reranker (optional) | cross-encoder (`BAAI/bge-reranker-base`) behind `Reranker` Protocol | Controlled experiment; off by default |
| LLM | Provider-agnostic `LLMClient` Protocol; structured output via JSON schema/tool-calling | No vendor lock-in; provider chosen in ADR-002 |
| Parsing | `pymupdf` (PDF), `beautifulsoup4`+`trafilatura` (HTML), `markdown-it-py` (MD) | |
| Dedup | exact hash (sha256 of normalized text) + near-dup (MinHash via `datasketch`) | |
| Tracing | DB trace tables (always on) + Langfuse (optional, flag) | Debuggable offline without extra infra; add MLflow for experiment tracking in eval only |
| Testing | pytest, pytest-asyncio, respx, testcontainers (Postgres, Qdrant) | |
| Quality | `ruff`, `mypy --strict`, `import-linter` | See AGENTS.md |
| Packaging | Docker multi-stage + compose (`api`, `db`, `qdrant`, optional `langfuse`) | |

## 4. Folder structure

```
agentic-rag-assistant/
├── AGENTS.md  ARCHITECTURE.md  PLAN.md  README.md  LICENSE
├── pyproject.toml  uv.lock  Makefile  Dockerfile  docker-compose.yml  .env.example  alembic.ini
├── migrations/versions/
├── corpora/<name>/
│   ├── corpus.yaml                       # source list, licenses, version/date fetched, include/exclude rules
│   └── raw/                              # git-ignored if large; manifest checked in with hashes
├── eval/
│   ├── datasets/<name>/<version>/
│   │   ├── questions.jsonl               # question, answerable, gold evidence spans, reference answer
│   │   └── README.md                     # how questions were written (BEFORE tuning), annotator, date
│   ├── experiments/*.yaml                # controlled experiment configs
│   └── results/                          # generated only
├── docs/ adr/  diagrams/  failure-cases.md  results/
├── notebooks/                            # analysis only; reads eval_runs, no logic
├── scripts/                              # ingest_corpus.py run_eval.py build_report.py
├── src/groundrag/
│   ├── config.py  logging.py  errors.py
│   ├── db/ (base.py session.py models/)
│   ├── schemas/                          # API + internal Pydantic models
│   ├── repositories/
│   ├── ingestion/
│   │   ├── discover.py  parsers/{pdf,html,markdown}.py  cleaning.py  metadata.py
│   │   ├── chunking/{base,recursive,heading_aware}.py  dedupe.py  pipeline.py
│   ├── embeddings/  {base.py (Embedder, SparseEmbedder), st_embedder.py, sparse.py}
│   ├── retrieval/
│   │   ├── base.py                       # Retriever Protocol, RetrievalConfig, RetrievedChunk
│   │   ├── dense.py  hybrid.py  filters.py  rerank.py  qdrant_store.py
│   ├── llm/  {base.py, anthropic.py, openai_compat.py, fake.py, prompts/*.md}
│   ├── agent/
│   │   ├── state.py                      # AgentState (TypedDict/Pydantic)
│   │   ├── graph.py                      # builds the LangGraph
│   │   ├── nodes/ classify.py retrieve.py grade_evidence.py rewrite_query.py
│   │   │          generate.py validate_citations.py tools.py finalize.py abstain.py
│   │   └── policies.py                   # limits: max_retries, max_tool_calls, thresholds
│   ├── tools/  {base.py, calculator.py, doc_lookup.py, registry.py}
│   ├── services/  {ingestion_service, query_service, approval_service, eval_service}.py
│   ├── evaluation/
│   │   ├── dataset.py  retrieval_metrics.py  answer_metrics.py  faithfulness.py
│   │   ├── citation_metrics.py  runner.py  report.py
│   ├── tracing/  {base.py, db_tracer.py, langfuse_tracer.py}
│   ├── api/  {app.py, deps.py, errors.py, v1/{ingest,query,runs,approvals,evals,chunks,health}.py}
│   └── cli.py                            # groundrag ingest|query|eval
└── tests/ unit/ integration/ contract/ fixtures/{docs,eval_mini}/
```

**Dependency rule (import-linter):** `api → services → (agent | ingestion | retrieval | evaluation) → repositories/ db`;
`agent → retrieval, llm, tools, tracing` (via Protocols); `retrieval`, `embeddings`, `llm`, `tools`
never import `agent` or `api`; `evaluation` may call the **same** `QueryService`/`Retriever` the API uses
(no duplicate retrieval logic).

## 5. Database schema (PostgreSQL)

Conventions: `id UUID PK DEFAULT gen_random_uuid()`, `created_at timestamptz`, snake_case, Postgres
enums, JSONB only for raw/config payloads we don't filter on.

### 5.1 Corpus & provenance
```
corpora               (id, name UNIQUE, description, license TEXT, manifest_hash TEXT, created_at)

documents             (id, corpus_id FK, source_uri TEXT, title TEXT,
                       doc_type ENUM(pdf,html,markdown), content_hash TEXT,        -- sha256 of normalized text
                       language TEXT, author TEXT NULL, published_at DATE NULL,
                       fetched_at timestamptz, version_label TEXT NULL,            -- e.g. "PG 16.3"
                       metadata JSONB, ingest_status ENUM(pending,parsed,indexed,failed),
                       UNIQUE(corpus_id, content_hash))

chunking_configs      (id, strategy TEXT, chunk_size_tokens INT, overlap_tokens INT,
                       params JSONB, config_hash TEXT UNIQUE)

chunks                (id, document_id FK, chunking_config_id FK, chunk_index INT,
                       text TEXT NOT NULL, text_hash TEXT, token_count INT,
                       section_path TEXT[],                 -- ["Chapter 11", "11.2 Index Types"]
                       page_start INT NULL, page_end INT NULL,
                       char_start INT NOT NULL, char_end INT NOT NULL,   -- offsets into normalized document text
                       is_duplicate_of UUID NULL REFERENCES chunks(id),
                       UNIQUE(document_id, chunking_config_id, chunk_index))

index_collections     (id, name UNIQUE /* qdrant collection */, chunking_config_id FK,
                       dense_model TEXT, dense_dim INT, sparse_model TEXT NULL,
                       chunk_count INT, built_at, status ENUM(building,ready,stale))

ingestion_jobs        (id, corpus_id FK, status ENUM(queued,running,completed,failed),
                       params JSONB, counts JSONB /* docs, chunks, dupes, failures */,
                       error TEXT, started_at, finished_at)
ingestion_errors      (id, job_id FK, source_uri, stage TEXT, message TEXT)
```
Qdrant point id = `chunks.id`. Qdrant payload: `document_id, corpus, doc_type, title, section_path, page_start,
published_at, version_label` (the fields usable in metadata filters). Postgres is the source of truth; Qdrant is rebuildable.

### 5.2 Query, agent runs, traces
```
conversations         (id, created_at, metadata JSONB)
messages              (id, conversation_id FK, role ENUM(user,assistant), content TEXT, agent_run_id FK NULL)

agent_runs            (id, conversation_id FK NULL, query TEXT,
                       query_class ENUM(factual,calculation,lookup,chitchat,out_of_scope,ambiguous),
                       status ENUM(answered,abstained,needs_clarification,pending_approval,rejected,error),
                       answer JSONB,                         -- validated AnswerPayload (see §6.2)
                       retrieval_config JSONB, agent_policy JSONB, model TEXT, prompt_versions JSONB,
                       latency_ms INT, input_tokens INT, output_tokens INT, cost_usd NUMERIC,
                       trace_id TEXT NULL, error TEXT NULL, git_sha TEXT)

agent_steps           (id, agent_run_id FK, ordinal INT, node TEXT, input JSONB, output JSONB,
                       latency_ms INT, error TEXT NULL)

retrieved_passages    (id, agent_run_id FK, chunk_id FK, rank INT, score REAL,
                       stage ENUM(dense,sparse,fused,reranked), attempt INT)   -- attempt>1 after query rewrite

citations             (id, agent_run_id FK, chunk_id FK, ordinal INT, quote TEXT,
                       claim_text TEXT, validated BOOL, validation_method TEXT)

tool_calls            (id, agent_run_id FK, tool_name TEXT, args JSONB, result JSONB NULL,
                       consequential BOOL, approval_status ENUM(not_required,pending,approved,rejected),
                       decided_by TEXT NULL, decided_at timestamptz NULL, error TEXT NULL)
```

### 5.3 Evaluation
```
eval_datasets         (id, name, version, path, content_hash, question_count, created_at, UNIQUE(name,version))

eval_questions        (id, dataset_id FK, qid TEXT, question TEXT, answerable BOOL,
                       reference_answer TEXT NULL, category TEXT, difficulty TEXT,
                       gold_evidence JSONB NOT NULL,   -- [{doc_source_uri, char_start, char_end, quote}]
                       UNIQUE(dataset_id, qid))
   -- Gold evidence is stored as DOCUMENT SPANS, not chunk ids, so it stays valid when chunking changes.
   -- A retrieved chunk is "relevant" iff its [char_start,char_end) overlaps a gold span by ≥ 50% of the span
   -- or ≥ 50% of the chunk (rule recorded in eval config).

eval_runs             (id, dataset_id FK, experiment_name TEXT, config JSONB NOT NULL, -- chunking, embedder, retrieval, rerank, k, LLM, prompts
                       git_sha TEXT, status ENUM(running,completed,failed),
                       metrics JSONB,                        -- aggregate, produced by runner
                       started_at, finished_at)

eval_results          (id, eval_run_id FK, question_id FK, agent_run_id FK NULL,
                       retrieved_chunk_ids UUID[], retrieval_hits JSONB,    -- per-k relevance
                       recall_at_k JSONB, mrr REAL, ndcg REAL,
                       faithfulness REAL NULL, citation_precision REAL NULL, citation_coverage REAL NULL,
                       answer_correct BOOL NULL, abstained BOOL, abstention_correct BOOL NULL,
                       latency_ms INT, cost_usd NUMERIC, judge_rationale TEXT NULL)
```
Required indexes: `chunks(document_id)`, `chunks(chunking_config_id)`, `retrieved_passages(agent_run_id)`,
`agent_steps(agent_run_id, ordinal)`, `eval_results(eval_run_id)`, `documents(corpus_id, ingest_status)`.

## 6. API contracts (REST, `/api/v1`)

Conventions: JSON `snake_case`; RFC 9457 `application/problem+json` errors; cursor pagination;
OpenAPI snapshot-tested; request IDs via `X-Request-ID` (echoed and logged).

| Method & path | Purpose |
|---|---|
| `GET /health/live`, `/health/ready` | liveness; readiness checks Postgres **and** Qdrant |
| `POST /ingest` | start ingestion for a corpus (202 + job) |
| `GET /ingest/{job_id}` | status, counts, errors |
| `GET /documents`, `GET /documents/{id}` | provenance browser |
| `GET /chunks/{id}` | passage text + provenance (used to render citations) |
| `POST /retrieve` | retrieval only (debug/eval); returns scored chunks |
| `POST /query` | full agent answer |
| `GET /runs/{id}` , `/runs/{id}/trace` | stored run and step-by-step trace |
| `POST /approvals/{tool_call_id}` | approve/reject a pending consequential tool call |
| `POST /evals/runs`, `GET /evals/runs/{id}` | launch / read an evaluation run |

### 6.1 `POST /query`
Request
```json
{
  "query": "When does PostgreSQL choose a bitmap scan over an index scan?",
  "conversation_id": null,
  "filters": {"doc_type": ["html"], "version_label": ["16"]},
  "options": {"top_k": 5, "mode": "hybrid", "rerank": false}
}
```
Response `200` — `AnswerPayload` (always this shape; `status` discriminates)
```json
{
  "run_id": "uuid",
  "status": "answered",
  "answer": "A bitmap scan is chosen when ... [1][2]",
  "citations": [
    {"marker": 1, "chunk_id": "uuid", "document_title": "11.2 Index Types",
     "source_uri": "https://...", "section_path": ["Chapter 11"], "page": null,
     "quote": "exact supporting sentence from the chunk"}
  ],
  "followup_question": null,
  "abstain_reason": null,
  "pending_approval": null,
  "usage": {"latency_ms": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
}
```
Other statuses: `abstained` (`abstain_reason` ∈ `insufficient_evidence|out_of_scope|citation_validation_failed`,
`answer` is a fixed refusal template, `citations: []`), `needs_clarification` (`followup_question` set),
`pending_approval` (`pending_approval: {tool_call_id, tool, args, reason}`; client then calls
`POST /approvals/{id}` and the run resumes), `rejected`.

**Invariants (enforced in code and tested):**
1. `status=answered` ⇒ `citations` non-empty and **every** citation `quote` is a (whitespace-normalized) substring of the cited chunk's text.
2. Every `[n]` marker in `answer` maps to a citation; every citation is referenced.
3. A calculation answer cites the tool call result (`citations[].tool_call_id`) rather than a chunk.
4. No answer text is returned that failed validation.

### 6.2 `POST /retrieve`
Request: `{"query": "...", "top_k": 10, "mode": "dense|hybrid", "rerank": false, "filters": {...}}`
Response: `{"results":[{"chunk_id","score","rank","stage","text","document_title","section_path","source_uri"}], "latency_ms": 0}`

### 6.3 `POST /ingest`
`{"corpus": "pg16-docs", "chunking": {"strategy": "heading_aware", "chunk_size_tokens": 400, "overlap_tokens": 50},
 "embedding": {"dense_model": "BAAI/bge-small-en-v1.5", "sparse_model": "bm25"}, "rebuild": false}` → `202 {job_id}`.
Ingestion is **idempotent**: unchanged `content_hash` ⇒ skipped; changed ⇒ new document row.

### 6.4 Internal Protocols
```python
class Embedder(Protocol):
    name: str; dim: int
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
class Retriever(Protocol):
    async def retrieve(self, query: str, cfg: RetrievalConfig) -> list[RetrievedChunk]: ...
class Reranker(Protocol):
    async def rerank(self, query: str, chunks: Sequence[RetrievedChunk], top_n: int) -> list[RetrievedChunk]: ...
class LLMClient(Protocol):
    async def generate_structured(self, *, system: str, user: str, schema: type[T], params: LLMParams) -> LLMResult[T]: ...
class Tool(Protocol):
    name: str; consequential: bool; args_schema: type[BaseModel]
    async def run(self, args: BaseModel) -> ToolResult: ...
```

## 7. Agent workflow (LangGraph)

```
        ┌──────────┐
 query ─►│ classify │──out_of_scope/chitchat──────────────────────────► abstain ─► finalize
        └────┬─────┘
             │ calculation / lookup                  ambiguous ─► ask_followup ─► finalize
             ▼
        ┌─────────┐   ┌────────────┐  validate args  ┌──────────────┐
        │  tools  │──►│ approval?  │────────────────►│ execute tool │──┐
        └─────────┘   │ (interrupt)│                 └──────────────┘  │
             factual  └────────────┘                                   │
             ▼                                                         │
        ┌──────────┐   ┌────────────────┐ sufficient   ┌──────────┐   │
        │ retrieve │──►│ grade_evidence │─────────────►│ generate │◄──┘
        └────▲─────┘   └───────┬────────┘              └────┬─────┘
             │ rewrite (≤1x)   │ insufficient               ▼
             └─────────────────┤                    ┌────────────────────┐ valid
                               └─(after retry)─►abstain │ validate_citations │──────► finalize
                                                    └─────────┬──────────┘
                                                              │ invalid (regenerate ≤1x, then abstain)
```
- **State** (`AgentState`): query, filters, class, attempt, retrieved chunks, evidence grade, draft answer,
  validation result, tool calls, counters. Checkpointed in Postgres (needed for approval resume).
- **Policies (hard bounds, in `agent/policies.py`):** `max_retrieval_attempts=2`, `max_regenerations=1`,
  `max_tool_calls=3`, graph `recursion_limit=25`, per-run token/time budget → on breach: abstain with reason.
- **grade_evidence:** deterministic pre-filter (min score threshold, min number of chunks) **then** an LLM
  sufficiency check returning `{sufficient: bool, missing: str}`. Thresholds are config, calibrated on the eval set.
- **validate_citations:** deterministic (quote substring + marker mapping) **then** optional LLM entailment check
  of claim-vs-quote. Failure ⇒ regenerate once ⇒ abstain.
- **Prompt-injection stance:** retrieved text is *data*. The generate prompt wraps passages in delimiters and
  instructs the model to ignore instructions inside them; tools can't be triggered by retrieved content
  (tool selection happens in `classify` from the **user query only**).
- **Tools:** `calculator` (safe expression evaluator via `ast`, no `eval`), `doc_lookup` (structured lookup by
  document/section id; read-only). Any tool marked `consequential=True` (e.g., a stubbed `create_ticket`)
  pauses via LangGraph `interrupt` until `POST /approvals/{id}`.

## 8. Retrieval design

- **Dense-only** baseline: cosine over normalized embeddings.
- **Hybrid:** Qdrant Query API with `prefetch` (dense + sparse) fused by RRF; `k_prefetch` configurable.
- **Rerank (optional):** cross-encoder over top-N, return top-k. Measured, not assumed.
- **Filters:** `corpus`, `doc_type`, `version_label`, `published_at` range, `section_path` prefix.
- **Collections** are named `chunks__{chunking_hash[:8]}__{dense_slug}` (or `chunks__{chunking_hash[:8]}__{dense_slug}__{sparse_slug}` with named `"dense"` + `"sparse"` vectors) so chunk-size/embedding experiments
  coexist and are reproducible; `index_collections` records what each contains.

## 9. Evaluation harness

| Area | Metric | Definition / method |
|---|---|---|
| Retrieval | Recall@k (k∈{1,3,5,10}), hit rate, MRR, nDCG@k | Relevance via gold-span overlap rule (§5.3); answerable questions only |
| Answer | correctness | LLM-judge vs reference answer **plus** human spot-check of a sample (report agreement) |
| Faithfulness | claim-level support | Decompose answer into claims; each must be entailed by cited chunk text (judge); report % supported |
| Citation | precision, coverage | precision = valid citations that support the claim / all citations; coverage = claims with ≥1 valid citation / all claims |
| Abstention | quality | On unanswerable questions: abstain rate (should be high); on answerable: false-abstain rate (should be low) |
| Ops | p50/p95 latency, cost/query | From `agent_runs` |

**Controlled experiments:** change **one variable at a time** (chunk size, overlap, embedder, dense vs hybrid,
rerank on/off, top-k) against the **same frozen dataset version**; configs in `eval/experiments/*.yaml`;
each run stored in `eval_runs` with `git_sha`. Dataset questions are written **before** tuning and not edited
after results are seen; any change creates a new dataset version. Include ≥ 15% unanswerable questions.
Report confidence intervals (bootstrap) when n < 100.

## 10. Observability

Every run writes `agent_runs`, `agent_steps`, `retrieved_passages`, `citations`, `tool_calls` (always on).
Optional Langfuse exporter behind `TRACING_BACKEND=langfuse`. Structured logs via `structlog` with
`request_id`, `agent_run_id`. Never log full prompts containing user data at INFO.

## 11. Security & safety

- Keys via env only; redact in logs/traces. `.env.example` lists names only.
- Corpus licenses recorded in `corpus.yaml`; only ingest content you may redistribute/use.
- Calculator uses an AST allow-list (no `eval`/`exec`). Tool args validated by Pydantic; reject unknown fields.
- Consequential tools never run without an `approved` row (tested).
- Output filter: refuse to return answers whose citations fail validation.
- Rate-limit `/query`; cap query length; cap `top_k`.

## 12. Testing strategy

| Layer | What |
|---|---|
| Unit | parsers (fixture docs), chunkers (boundaries/overlap/offset correctness), dedupe, metrics (vs hand-computed values), calculator safety, citation validator, each agent node with `FakeLLM` |
| Integration | ingestion → Postgres + Qdrant (testcontainers); retrieval modes; API; checkpoint/resume around approval |
| Graph tests | table-driven: input state → expected path through graph (abstain, rewrite-once, regenerate-once, tool+approval) |
| Contract | OpenAPI snapshot; `AnswerPayload` invariants (§6.1) property-tested with Hypothesis |
| Eval smoke | 10-question mini dataset in `tests/fixtures/eval_mini` runs end-to-end in CI with `FakeLLM` + `FakeEmbedder` |

CI never calls paid APIs or downloads models (cache/`FakeEmbedder`); `live` marker for manual runs.

## 13. Deployment

`docker compose up` → `api`, `db`, `qdrant` (+ optional `langfuse`). Embedding model weights baked/cached in image or
mounted volume. Deployment diagram + ingestion pipeline diagram in `docs/diagrams/`. Document deploy steps
in README only after executing them.

## 14. Decision log

| ID | Decision | Status |
|---|---|---|
| ADR-001 | Qdrant over FAISS (filters + hybrid) | accepted |
| ADR-002 | Generator = hosted LLM (Anthropic API) behind `LLMClient`; judge = different vendor family via OpenAI-compatible endpoint; `FakeLLM` for CI. Exact model names/prices recorded at M6 | accepted (names pending M6) |
| ADR-003 | Gold evidence as document spans, not chunk ids | accepted |
| ADR-004 | LangGraph for control flow; LangChain only for utilities | accepted |
| ADR-005 | Abstain on any citation validation failure | accepted |
| D-01 | Corpus = PostgreSQL 16 documentation subset (change only before M2) | accepted |
| ADR-006 | Demo hosting: single VPS + Docker Compose + Caddy; deploy via GitHub Actions + GHCR | accepted |
| ADR-007 | Public demo: budget cap, rate limit, canned-examples fallback, `DEMO_READ_ONLY` | accepted |
| ADR-008 | Default retrieval = Hybrid RRF (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`, `400/50`, `k_prefetch=30`); cross-encoder rerank opt-in | accepted |

## 15. Delivery architecture (repo, CI/CD, demo)

Full runbook: `DEVELOPMENT.md`. Scaffold files already in the repo (verified in M1, not rewritten):
`pyproject.toml`, `uv.lock`, `Makefile`, `.pre-commit-config.yaml`, `.vscode/`, `.devcontainer/`, `Dockerfile`,
`docker-compose.yml`, `docker-compose.prod.yml`, `Caddyfile`, `.github/workflows/{ci,release,deploy}.yml`,
`.github/dependabot.yml`, PR/issue templates, `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `README.md` (skeleton).

```
 dev laptop / Codespace ──push──► GitHub (PR) ──► Actions CI: quality → integration → security → docker build
                                         │ squash-merge to main (protected, linear history)
                                         ▼
                      git tag vX.Y.Z ──► release.yml ──► ghcr.io/<owner>/<repo>:X.Y.Z
                                         ▼
          manual `Deploy demo` (environment `demo`, reviewer approval) ──ssh──► VPS
                                         docker compose pull/up + alembic upgrade head
                       Internet ──► Caddy (auto-HTTPS) ──► api / ui / qdrant / db
```

- **Environments:** `local` (compose), `ci` (ephemeral), `demo` (VPS). No staging; the demo is the only deployed target.
- **Config:** 12-factor; env vars only; `.env.example` is the contract; prod secrets live in `/opt/app/.env.prod` and GitHub Secrets.
- **Versioning:** SemVer tags; image tags = version; DB migrations run on deploy and must be backward compatible with the previous image for one release.
- **Quality gates (required checks on `main`):** `quality`, `integration`, `security`, `docker`.
- **Supply chain:** `uv.lock` committed and installed with `--frozen`; Dependabot weekly; `pip-audit` and `gitleaks` in CI; GitHub secret-scanning push protection; non-root container user.
- **Demo mode:** `DEMO_READ_ONLY=true` makes mutating endpoints return 403 (implemented in the final milestone, with tests).
- **Demo cost control:** `QUERY_DAILY_BUDGET_USD` cap, per-IP rate limit, canned-examples fallback; provider-side spend limits.
- **Observability on the demo:** structured JSON logs to stdout (Docker log rotation configured); `/health/live` and `/health/ready`; add an uptime check (e.g., a free external monitor) after deploy.
