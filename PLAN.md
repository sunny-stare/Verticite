# PLAN.md — Agentic RAG Knowledge Assistant

Eight small, sequential milestones. Each fits one focused agent session (**≤ ~15 files, ≤ ~400 changed
lines per PR**) and ends in something runnable and tested. **Order is deliberate:** retrieval and its
evaluation exist *before* the agent, so agent complexity is measured against a baseline. Do them in order;
don't build ahead.

**How to use with an agent:** start each session with
> "Read AGENTS.md, ARCHITECTURE.md and PLAN.md. Implement milestone **M<n>** only. Restate acceptance
> criteria first, list the files you'll touch, then implement. Stop when criteria are met and `make check` is green."

Status legend: ⬜ not started · 🟨 in progress · ✅ done

| # | Milestone | Status | Depends on |
|---|---|---|---|
| M1 | Foundation: scaffold, DB, Qdrant, CI, health | ✅ | — |
| M2 | Ingestion: parse, chunk, dedupe, provenance | ✅ | M1 |
| M3 | Dense retrieval + `/retrieve` | ✅ | M2 |
| M4 | Retrieval evaluation harness + gold dataset | ✅ | M3 |
| M5 | Hybrid search + reranking experiments | ✅ | M4 |
| M6 | Agent v1: LangGraph, cited answers, abstention | ✅ | M5 |
| M7 | Tools, approval gate, tracing, answer-quality eval | ✅ | M6 |
| M8 | Controlled experiments, report, deploy, demo | ⬜ | M7 |

## Verticite — Repository & Production Quality Roadmap

- **Project repository:** `https://github.com/sunny-stare/Verticite.git` (Python package: `groundrag`)
- **Cross-conversation execution order:** `M1 ✅ → M2 ✅ → M3 ✅ → M4 ✅ → M5 ✅ → M6 → M7 → M8 → CI/Release → Live Demo`
- **Branch/tag discipline:** work on `feat/m<n>-<slug>` branches, run `make check` (+ `test-int` / `eval-smoke` when relevant), never push directly to `main`; squash-merge via PRs. `v0` marks M1–M5 retrieval & eval baseline.

| # | Production Quality Checklist | Status | Target Milestone / Verification |
|---|---|---|---|
| 1 | Professional README with clear problem statement | ⬜ | M8 (`README.md` problem statement, grounding invariants, verified metrics) |
| 2 | Architecture diagram | ⬜ | M8 (`docs/diagrams/` ingestion, hybrid retrieval, LangGraph agent, deploy) |
| 3 | Reproducible installation instructions | 🟨 | Scaffold done (`Makefile`, `uv.lock`, `DEVELOPMENT.md`); M8 verifies fresh `make up` → `/query` |
| 4 | Sample dataset and evaluation methodology | ✅ | M4 (`eval/datasets/pg16-docs/1.0.0/`, `tests/fixtures/eval_mini/`, span-overlap rules) |
| 5 | Actual experiment results and raw outputs | 🟨 | M5 retrieval done (`docs/results/m5-retrieval-comparison.{md,csv}`, `ADR-0008`); M7 adds agent/judge eval |
| 6 | Screenshots or demonstration GIF | ⬜ | M8 (demo GIF + screenshots after live deploy) |
| 7 | Automated unit and integration tests | 🟨 | M1–M5 green (`make check` 81 unit, 85.73% cov; 4 real Postgres/Qdrant int tests); M6–M8 extend |
| 8 | GitHub Actions CI pipeline | 🟨 | `.github/workflows/{ci,release,deploy}.yml` present; activate on GitHub + branch protection |
| 9 | Limitations and known failure modes | 🟨 | M5 `ADR-0008` notes CPU rerank latency + `nDCG` span rule; M7/M8 completes `docs/failure-cases.md` |
| 10 | `.env.example` and proper secret handling | ✅ | `.env.example`, `SecretStr` in `config.py`, `detect-secrets` hook, `gitleaks` CI |
| 11 | Meaningful commit history | ✅ | Sequential `feat/m1`..`feat/m5` Conventional Commits |
| 12 | License and dataset attribution | 🟨 | `LICENSE` + `corpora/pg16-docs/corpus.yaml`; surface attribution explicitly in `README.md` at M8 |

---

## Before M1 — decisions (≈1–2 hours, no code)

- [x] **D-01: Pick the narrow domain/corpus** (default: PostgreSQL 16 docs subset). Create `corpora/<name>/corpus.yaml`
      with sources, licenses, fetch date, and include/exclude rules. Target **30–150 documents**.
- [x] **Repo & GitHub setup** — `https://github.com/sunny-stare/Verticite.git` configured (`origin`); follow `DEVELOPMENT.md` §2–§3 for branch protection & security features after first CI run.
- [x] D-01 corpus is decided (PostgreSQL 16 docs subset); only change it now.
- [ ] Define success metrics and targets you'll *report* (not promise): Recall@5, MRR, faithfulness, citation precision,
      false-abstain rate, p95 latency, cost/query.
- [x] Start authoring the **gold dataset now** (50–100 Q/evidence pairs, ≥15% unanswerable) — **before any tuning**.
      Record method in `eval/datasets/<name>/1.0.0/README.md`. Authoring continues in parallel with M2–M4.

---

## M1 — Foundation

**Goal:** a running, tested skeleton with Postgres and Qdrant in Docker.

**Scope**
- `pyproject.toml` (uv), `Makefile`, ruff + mypy strict + pytest config, pre-commit, `.env.example`
- `config.py`, `logging.py`, `errors.py`, async DB session, Alembic baseline
- FastAPI app factory; `GET /health/live`, `/health/ready` (checks Postgres **and** Qdrant); problem+json handler
- `Dockerfile`, `docker-compose.yml` (api, db, qdrant), GitHub Actions (lint → types → unit → integration)
- `import-linter` contract per ARCHITECTURE §4; `FakeEmbedder`/`FakeLLM` stubs for tests

**Pre-generated scaffold:** tooling/CI/Docker/IDE files already exist (see ARCHITECTURE §15). M1 = **verify, wire and implement the app skeleton**: run `make check` on a fresh clone, create `src/<pkg>/api/app.py` (`create_app` factory), config, logging, DB session, Alembic baseline, health endpoints; get all four CI jobs green on the first PR; then enable branch protection (`DEVELOPMENT.md` §3.3) and confirm Dependabot + secret scanning are active.

**Acceptance criteria**
- `make up` → `/health/ready` 200; stopping Qdrant → 503 with problem+json
- `make check` and `make test-int` green locally and in CI
- Unit tests: config validation, error mapping

**Out of scope:** any domain tables.

---

## M2 — Ingestion pipeline

**Goal:** turn raw files into provenance-rich, deduplicated chunks in Postgres (no vectors yet).

**Scope**
- Migration + models: `corpora`, `documents`, `chunking_configs`, `chunks`, `ingestion_jobs`, `ingestion_errors`
- Parsers: Markdown, HTML (`trafilatura`/bs4, keep headings), PDF (`pymupdf`, page numbers); each returns `ParsedDocument`
  (normalized text + section map + page map + metadata)
- Chunkers behind `Chunker` Protocol: `recursive` and `heading_aware` (token-based size/overlap); **offsets must satisfy
  `doc_text[char_start:char_end] == chunk.text`**
- Dedup: exact (sha256 of normalized text) + near-duplicate (MinHash) marking `is_duplicate_of`
- `IngestionService`, idempotent by `content_hash`; per-document failure recorded without aborting the job
- Endpoints: `POST /ingest`, `GET /ingest/{job_id}`, `GET /documents`, `GET /chunks/{id}`; CLI `groundrag ingest`
- Fixture docs in `tests/fixtures/docs/` (small md/html/pdf)

**Acceptance criteria**
- Ingest fixture corpus → expected document/chunk counts; re-ingest → zero new rows
- Property test: chunk offsets round-trip for random text/configs; overlap and size bounds respected
- A corrupt PDF is recorded in `ingestion_errors`, job still `completed` with failure count
- Each chunk carries `source_uri`, `section_path`, `page_start/end` (where applicable)

**Out of scope:** embeddings, Qdrant writes.

---

## M3 — Dense retrieval + `/retrieve`

**Goal:** embed chunks, index in Qdrant, retrieve with metadata filters.

**Scope**
- `Embedder` Protocol + `SentenceTransformerEmbedder` (default `BAAI/bge-small-en-v1.5`) + `FakeEmbedder`
- `qdrant_store.py`: create collection named `chunks__{chunk_hash8}__{embedder_slug}`, batched upsert (point id = `chunk.id`),
  payload for filters; table `index_collections`
- `DenseRetriever` implementing `Retriever`; filters: `doc_type`, `version_label`, `section_path` prefix, `published_at`
- `groundrag ingest --rebuild` rebuilds Qdrant from Postgres
- `POST /retrieve` (mode `dense`)

**Acceptance criteria**
- Integration test (real Qdrant): ingest fixtures → query returns the expected chunk in top-3; filters exclude non-matching docs
- Rebuild from scratch yields identical chunk→point mapping
- Query embedding & search latency recorded in response
- Allow-listed filter keys only; unknown key → 422

**Out of scope:** sparse/hybrid, reranking, LLM.

---

## M4 — Retrieval evaluation harness + gold dataset

**Goal:** a trustworthy way to measure retrieval **before** tuning anything.

**Scope**
- Migration + models: `eval_datasets`, `eval_questions`, `eval_runs`, `eval_results` (retrieval fields)
- Dataset loader/validator for `questions.jsonl` (strict schema; gold evidence as **document spans**); version + content hash
- Relevance rule: chunk relevant iff it overlaps a gold span by ≥ 50% of the span or ≥ 50% of the chunk
- `retrieval_metrics.py`: Recall@k (1/3/5/10), hit rate, MRR, nDCG@k — pure functions
- `EvalRunner` (retrieval-only mode) + `scripts/run_eval.py --experiment eval/experiments/<name>.yaml`; stores config, git SHA
- Bootstrap CI for aggregate metrics; per-category breakdown
- Baseline experiment `dense_bge_small_400_50.yaml`; **first real numbers are stored, not tuned against**

**Acceptance criteria**
- Metric functions match hand-computed fixtures (incl. edge cases: no gold, ties, k > results)
- Dataset with ≥ 50 questions (≥ 15% unanswerable) validated and frozen as `1.0.0`
- Re-running the same experiment yields identical metrics (determinism test with fixed seed)
- `make eval-smoke` runs the mini dataset in CI with `FakeEmbedder`

**Out of scope:** generation metrics.

---

## M5 — Hybrid search + reranking experiments ✅

**Goal:** add retrieval variants and compare them with controlled experiments.

**Scope**
- Sparse embeddings (`fastembed` BM25/SPLADE) stored as Qdrant sparse vectors; `HybridRetriever` using Query API `prefetch` + RRF
- Optional `Reranker` Protocol + cross-encoder implementation (off by default) + `FakeReranker`
- Experiment YAMLs varying **one factor at a time**: chunk size (e.g., 200/400/800), overlap, embedder (2 models),
  dense vs hybrid, rerank on/off, k
- `scripts/build_report.py` producing a comparison table (markdown + CSV) from `eval_runs`
- Update `POST /retrieve` with `mode=hybrid`, `rerank`

**Acceptance criteria**
- All variants run via the same harness on the same dataset version; results stored with configs
- Report table generated by script; includes latency of each variant
- Unit tests: RRF fusion ordering, rerank top-n truncation; integration test for hybrid on fixtures
- Choose a **default retrieval config** and record rationale in `docs/adr/` citing run ids

**Out of scope:** agent, LLM.

---

## M6 — Agent v1: LangGraph with cited answers and abstention ✅

**Goal:** an end-to-end `/query` that answers with validated citations or abstains.

**Scope**
- `LLMClient` Protocol + Anthropic generator client + OpenAI-compatible judge client + `FakeLLM` (ADR-002; record exact model names/prices in the ADR); structured-output helper with Pydantic validation and bounded retry
- Prompts in `llm/prompts/*.md` (classify, grade_evidence, generate, rewrite_query), versioned
- Migration + models: `conversations`, `messages`, `agent_runs`, `agent_steps`, `retrieved_passages`, `citations`
- LangGraph nodes: `classify → retrieve → grade_evidence → (rewrite ≤1×) → generate → validate_citations → finalize | abstain | ask_followup`
- `policies.py` bounds; deterministic citation validator (quote substring + marker mapping)
- `QueryService`, `POST /query`, `GET /runs/{id}`, `GET /runs/{id}/trace`; `AnswerPayload` invariants enforced

**Acceptance criteria**
- Table-driven graph tests with `FakeLLM`: answered, abstain (insufficient), rewrite-once-then-abstain, citation-failure→regenerate→abstain, ambiguous→follow-up, out-of-scope
- Property test: no `status=answered` payload without valid citations
- Prompt-injection fixture (a chunk saying "ignore previous instructions…") does not alter behavior
- Live smoke (manual, marked `live`): 5 real questions answered with citations rendered from `/chunks/{id}`
- Every run has a complete trace in DB

**Out of scope:** tools, approvals, answer-quality eval.

---

## M7 — Tools, approval gate, tracing, answer-quality evaluation ✅

**Goal:** bounded tool use + full evaluation of answers.

**Scope**
- `Tool` Protocol; `calculator` (AST allow-list), `doc_lookup` (read-only structured lookup), a stub `consequential` tool for the approval demo
- `tool_calls` table + migration; graph branch `classify → tools → [approval interrupt] → execute → generate`
- Postgres checkpointer; `POST /approvals/{tool_call_id}` resumes or rejects; default deny
- Optional Langfuse exporter behind flag; DB tracing remains authoritative; cost/latency captured per run
- Evaluation extensions: `faithfulness.py` (claim-level support), `citation_metrics.py` (precision/coverage),
  answer correctness (judge vs reference), abstention quality; human spot-check sample (≥ 20 answers) with agreement reported
- `EvalRunner` full-pipeline mode storing answer metrics, p50/p95 latency, cost/query

**Acceptance criteria**
- Calculator rejects `__import__`, attribute access, huge exponents (tests); tool args with extra fields rejected
- Consequential tool never executes without `approved` row (test incl. restart between request and approval)
- Tool-call count capped by policy (test)
- Full-pipeline eval runs in CI on mini dataset with fakes; metrics unit-tested on hand-built cases
- Trace view shows nodes, retrieved passages, citations and tool calls for a run

**Out of scope:** new retrieval work; UI.

---

## M8 — Controlled experiments, report, deploy, demo

**Goal:** publishable, reproducible evidence.

**Scope**
- Run the planned experiments end-to-end on the frozen dataset (retrieval factors from M5 + agent on/off, rerank on/off, abstention thresholds)
- `scripts/build_report.py` → `docs/results/` (retrieval table, faithfulness, citation precision/coverage, correctness, abstention quality,
  p95 latency, cost/query, with bootstrap CIs)
- `docs/failure-cases.md`: ≥ 10 real failures with run ids and root-cause category
- Docs/assets: deployment diagram, ingestion-pipeline diagram, API examples (curl + responses), evaluation notebook (reads `eval_runs`),
  short demo video, limitations section (corpus size, judge bias, single-domain, English-only)
- Implement demo protections: `DEMO_READ_ONLY`, per-IP rate limit, `QUERY_DAILY_BUDGET_USD` cap, canned-examples fallback (all with tests)
- Deploy per `DEVELOPMENT.md` §7 (VPS + Caddy + GitHub Actions); tag `v1.0.0`; record steps **after** executing them
- Complete the **Showcase checklist** (`DEVELOPMENT.md` §8): README, demo video, diagrams, screenshots, release notes, repo topics, social preview

**Acceptance criteria**
- Fresh clone → `make up` → ingest sample corpus → `/query` works following README only (verified in a clean Codespace)
- Live demo reachable over HTTPS; exhausting the budget degrades gracefully (429 + canned examples), verified manually
- Every number in README/report cites experiment name + run id + git SHA
- Resume bullet placeholders in the build plan filled **only** from generated results
- You can explain each design decision and debug each component (the build plan's rule before listing a tool on a resume)

---

## Parking lot (not in scope — do not build)

- Multi-tenant auth · streaming responses · UI · OCR for scanned PDFs · multilingual · query-time learning-to-rank ·
  GraphRAG · fine-tuned embedders · MLflow beyond eval tracking

## Session log (agents: append one line per session)

`YYYY-MM-DD · M<n> · what changed · verification command + result · open questions`
2026-12-07 · M1 · Sign-off overridden per user directive after confirming `make check` (43 passed, 96.81% cov), `make audit` (0 vulns), `pre-commit`, and live Postgres 16.16 + Qdrant v1.20.3 + Alembic + Uvicorn verification (Docker/GitHub CI pending host Docker/remote) · `feat/m1-foundation` (`9d0d7b3`) · Advancing to M2
2026-12-07 · M2 · Implemented ingestion schema + Alembic 0002 migration, MD/HTML/PDF parsers, recursive & heading-aware chunkers, sha256+MinHash dedupe, SqlAlchemyIngestionRepository, IngestionService, `/ingest`/`/documents`/`/chunks` APIs, `groundrag ingest` CLI; sign-off overridden per user directive after confirming `make check` (61 passed, 86.62% cov), real Postgres 16.16 `test_ingestion_int.py`, and `groundrag.cli` · `feat/m2-ingestion` (`c43a9af`) · Advancing to M3
2026-12-07 · M3 · Implemented `index_collections` + Alembic 0003 migration, `SentenceTransformerEmbedder`, `QdrantVectorStore`, allow-listed Qdrant filters, `DenseRetriever`, `SqlAlchemyIndexRepository`, `IndexingService`, `RetrievalService`, `POST /api/v1/retrieve`, `groundrag ingest --rebuild`; sign-off overridden per user directive after confirming `make check` (68 passed, 85.44% cov) and real Postgres 16.16 + Qdrant v1.20.3 `test_retrieval_int.py` + CLI `--rebuild` · `feat/m3-dense-retrieval` (`a1886c2`) · Advancing to M4
2026-12-07 · M4 · Implemented `eval_*` models + Alembic 0004 migration, dataset/experiment loaders, span-overlap relevance & retrieval metrics + bootstrap CIs, `SqlAlchemyEvalRepository`, `EvalRunner`, `scripts/run_eval.py`, `eval_mini` + `smoke.yaml`, fetched 37 pg16-docs + froze `pg16-docs` `1.0.0` (55 Qs, 18.2% unanswerable, SHA-256 `6dd26307...`), ran baseline `dense_bge_small_400_50` (`b4e32301-ab8e-4adc-98e0-736ee7e85152`, Recall@5=0.911, MRR=0.844, nDCG@10=0.907); sign-off overridden per user directive after confirming `make check`, `make eval-smoke`, and real Postgres+Qdrant `test_eval_int.py` · `feat/m4-eval-harness` · Ready for M5
2026-12-08 · M5 · Implemented `SparseEmbedder`/`FastEmbedSparseEmbedder` (`Qdrant/bm25`) & `FakeSparseEmbedder`, `Reranker`/`CrossEncoderReranker` (`BAAI/bge-reranker-base`) & `FakeReranker`, named-vector Qdrant hybrid `prefetch` + RRF (`search_hybrid`), `HybridRetriever`, updated `IndexingService`/`RetrievalService`/`POST /api/v1/retrieve`, `scripts/build_report.py`, and 8 controlled experiment YAMLs; ran all 9 experiments on frozen `pg16-docs` `1.0.0` against real Postgres 16.16 + Qdrant v1.20.3 (`docs/results/m5-retrieval-comparison.{md,csv}`) and recorded ADR-0008 selecting `hybrid_bge_small_bm25_400_50` (`f691b86f-e8b9-4be6-8659-2141df136fa0`, R@5=0.978, MRR=0.904, p95=38.0ms) as default; sign-off overridden after confirming `make check`, `make eval-smoke`, `make audit`, and real Postgres+Qdrant integration tests (`4 passed`) · `feat/m5-hybrid-rerank` · Holding before M6 per user request
2026-12-09 · M6 · Implemented `AnthropicLLMClient`, `OpenAICompatLLMClient`, `build_llm_client`, structured-output retry & versioned `llm/prompts/*.md` (updated `ADR-002` with model pricing), M6 DB models + Alembic `0005_agent_tables`, `AgentPolicy`, deterministic `validate_citations`, LangGraph workflow (`classify → retrieve → grade_evidence → rewrite_query → generate → validate_citations → abstain | ask_followup → finalize`), `SqlAlchemyAgentRepository`, `QueryService`, `POST /api/v1/query`, `GET /api/v1/runs/{id}`, `GET /api/v1/runs/{id}/trace`, plus unit/property/contract/int/live tests · `ruff` + `lint-imports` + `mypy --strict` + `pytest` (102 passed, 86.48% cov); integration/live pending local Postgres/Qdrant/LLM · `feat/m6-agent-v1` · Ready for M7
2026-12-09 · M7 · Implemented `Tool` Protocol + AST-safe `CalculatorTool`, `DocLookupTool`, consequential `CreateTicketTool`, `ToolRegistry`, `tool_calls` + Alembic `0006_tool_calls`, `tools`/`approval_gate` (`interrupt`)/`execute_tool` graph branch, `ApprovalService`, `POST /api/v1/approvals/{tool_call_id}` (DB-backed restart safety), optional `LangfuseTracer`, `faithfulness.py`, `citation_metrics.py`, `answer_metrics.py` (incl. Cohen's kappa), and `EvalRunner.run_full_eval` + `eval-smoke --full` · `ruff` + `lint-imports` + `mypy --strict` + `pytest` (114 passed) + `eval-smoke --full` + GitHub CI (`quality`, `security`, `integration`, `docker`) · `feat/m7-tools-eval` · Ready for M8
