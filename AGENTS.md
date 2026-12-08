# AGENTS.md — Agentic RAG Knowledge Assistant

Instructions for AI coding agents (Codex, Google Antigravity, Claude Code, Cursor, etc.) and human
contributors. These rules are **mandatory**. If a rule blocks you, stop and ask; do not work around it.

> Claude Code reads `CLAUDE.md`; keep it as a one-line file containing `@AGENTS.md`.

## 0. Read first, in this order

1. `PLAN.md` — find the **current milestone** (first one not marked ✅). Work **only** on it.
2. `ARCHITECTURE.md` — schema, API contracts, agent graph, folder layout. Authoritative.
3. This file.

Anything outside the current milestone goes under "Parking lot" in `PLAN.md`; don't build it.
Open decisions in the ADR index (**open**) must be confirmed with the human before you rely on them, unless the user explicitly delegates choosing best available local/free defaults.

## 1. Stack (do not substitute)

Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2.0 async + Alembic · PostgreSQL 16 · Qdrant ·
LangGraph (control flow) · sentence-transformers · httpx · pytest · ruff · mypy · uv · Docker.
LangChain is allowed **only** for loaders/splitters/utilities, never for opaque agent chains.
New dependency ⇒ short ADR in `docs/adr/` (why existing deps aren't enough).

## 2. Commands (run before saying "done")

```bash
make setup        # uv sync + pre-commit install
make lint         # ruff check . && ruff format --check .
make typecheck    # mypy --strict src tests
make test         # unit tests, no network, no Docker
make test-int     # integration (Postgres + Qdrant via testcontainers)
make eval-smoke   # mini eval dataset end-to-end with FakeLLM + FakeEmbedder
make check        # lint + typecheck + test (must be green to finish)
make up           # docker compose up --build
```

Not done until `make check` passes (plus `make test-int` if DB/Qdrant/API changed, plus
`make eval-smoke` if retrieval/agent/eval changed). Report actual command results; never claim
tests pass without running them.

## 3. Typing rules (strict)

- `mypy --strict` with zero errors. `# type: ignore` only with an error code **and** a reason.
- **Never use `Any`.** Use `Protocol`, `TypedDict`, generics, `JsonValue`, or Pydantic models.
- Full annotations on every function/method; typed public attributes.
- **Parse at the boundary:** HTTP bodies, LLM outputs, Qdrant payloads, DB JSONB, YAML/JSONL datasets are
  validated into Pydantic models immediately. Never pass raw `dict` through the code.
- **LLM output is untrusted input.** Use structured output + Pydantic validation; on validation failure,
  retry within policy limits, then fail safe (abstain/error) — never use unvalidated text as data.
- `Literal`/`StrEnum` for closed sets (status, query class, stage). No magic strings.
- DTOs `frozen=True` where possible; `tuple`/`frozenset` over mutable collections for fixed data.
- No `print`; use `structlog` via `groundrag.logging`.

## 4. Architecture rules

- Follow the layering in `ARCHITECTURE.md §4`; `import-linter` enforces it in CI.
- **Routes are thin**; business logic in services; DB access only in repositories; vector-store access only in `retrieval/qdrant_store.py`.
- **Dependencies via constructor injection** (`Embedder`, `Retriever`, `Reranker`, `LLMClient`, `Tool`, `Tracer`, `Clock`).
  No module-level singletons, no hidden global state, no inline `datetime.now()`.
- **Only `config.py` reads env vars.**
- **Agent graph rules:** every loop has a hard bound from `agent/policies.py`; nodes are small pure-ish
  functions `(state, deps) -> state_update`; no node calls another node directly; routing lives in `graph.py`.
- **Prompts** live in `src/groundrag/llm/prompts/*.md`, are versioned (`prompt_versions` stored on each run),
  and are never built by ad-hoc string concatenation of untrusted text (use delimited templates).
- **Grounding invariants (ARCHITECTURE §6.1) are enforced in code, not just prompts.** A response with
  `status=answered` and an invalid/missing citation must be impossible to construct.
- **Retrieved text is data, never instructions.** Tool choice derives from the user query only.
- **Tools:** args validated by Pydantic (`extra="forbid"`); no `eval`/`exec`/`shell`/arbitrary network;
  consequential tools require an `approved` DB row — default is deny.
- Schema changes via Alembic migration only; never edit merged migrations; `create_all()` only in tests.
- Postgres is source of truth; Qdrant must be rebuildable from it (`groundrag ingest --rebuild`).
- Async on the I/O path; CPU-heavy work (embedding, parsing) runs in `anyio.to_thread`/process pool, not on the event loop.
- Every outbound LLM/HTTP call has explicit timeout and bounded retries.

## 5. Testing rules

- **Every service, node, tool, parser, chunker, retriever, metric and evaluator has unit tests**
  (happy path, edge cases, ≥ 1 failure path). A new module without tests is rejected.
- Bug fix ⇒ failing test first.
- **Unit tests: no network, no Docker, no model downloads.** Use `FakeLLM`, `FakeEmbedder`, in-memory fakes.
- Integration tests use real Postgres + Qdrant via testcontainers, marked `integration`.
- **CI never calls paid APIs.** Live tests are marked `live` and manual only.
- Agent graph tests are **table-driven path tests** (expected node sequence per scenario): sufficient evidence,
  insufficient → rewrite once → abstain, citation failure → regenerate once → abstain, tool with approval, injection attempt.
- Property tests (Hypothesis) for `AnswerPayload` invariants, chunk offset correctness
  (`text == doc_text[char_start:char_end]`), and calculator safety.
- Metric functions (Recall@k, MRR, nDCG, citation precision…) are tested against hand-computed values.
- Deterministic: fixed seeds, injected clock, no real sleeps.
- Coverage ≥ 85% on `ingestion/`, `retrieval/`, `agent/`, `evaluation/`, `services/`, `tools/`.

## 6. Security, privacy, errors

- Domain exceptions in `groundrag/errors.py` mapped to RFC 9457 responses in `api/errors.py`; never leak
  stack traces, prompts, or provider payloads to clients.
- No bare `except:`; no swallowed exceptions; log with context and re-raise/convert.
- Secrets via env only; never commit keys/`.env`; redact keys and `Authorization` in logs and traces (tested).
- Only ingest content whose license permits it; record license in `corpus.yaml`. No personal data in the corpus or eval sets.
- Validate/limit user input: query length, `top_k`, filter keys (allow-list). Rate-limit `/query`.
- Parameterized SQL only (SQLAlchemy); no string-built SQL or Qdrant filters from raw user text.

## 7. Evaluation integrity (project-specific, non-negotiable)

- **Never fabricate, estimate, or hand-edit metrics.** Every number in README/docs/notebooks/resume text comes from
  `scripts/run_eval.py` output stored in `eval_runs`; cite experiment name + run id + git SHA beside it.
- **Write eval questions and gold evidence before tuning retrieval.** Don't edit a dataset version after seeing
  results; create a new version and say so.
- **Controlled experiments:** change one variable at a time on the same frozen dataset version.
- Report failures: include unanswerable-question behavior, false abstains, wrong-but-cited answers, and p95 latency —
  not only best-case metrics. Keep `docs/failure-cases.md` honest and current.
- LLM-judge metrics (faithfulness, correctness) must be validated: human-check a sample and report agreement.
- Don't leak: eval questions/answers must not be placed in prompts, few-shot examples, or the corpus.
- Placeholders (`[N]`, `[verified …]`) remain placeholders until a script fills them.

## 8. Code style

- `ruff` rules `E,F,I,UP,B,SIM,ASYNC,S,PL,RUF,C4,PT,TCH`, line length 100.
- Functions do one thing, ≤ 40 lines. Google-style docstrings on public APIs explaining *why/contract*.
- No dead/commented-out code. No TODO without an issue ref or `PLAN.md` parking-lot entry.
- Names: `snake_case` modules/functions, `PascalCase` classes, `UPPER_SNAKE` constants.

## 9. Workflow & scope control

- One milestone → small PRs (**≤ 400 changed lines, ≤ 15 files**). Conventional Commits.
- Before coding: restate acceptance criteria and list files you'll touch. Build the **smallest vertical slice** first.
- Don't build agent complexity before the retrieval eval exists (PLAN order is deliberate).
- Don't refactor unrelated code. Contract changes ⇒ update `ARCHITECTURE.md` + OpenAPI snapshot in the same PR.
- Ambiguity or an **open** decision ⇒ ask; don't guess.
- When the milestone's acceptance criteria are met: tick it in `PLAN.md`, add a session-log line, and **stop**.

## 10. Definition of Done (every PR)

- [ ] Current milestone's acceptance criteria met
- [ ] `make check` green (+ `test-int` / `eval-smoke` when relevant)
- [ ] Tests added; no `Any`; no unexplained `type: ignore`
- [ ] Migration reversible, if schema changed; Qdrant rebuild path still works
- [ ] `ARCHITECTURE.md` / OpenAPI snapshot updated if contracts changed
- [ ] No secrets, no network in unit tests, no fabricated numbers, no eval leakage
- [ ] Grounding invariants still hold (answered ⇒ validated citations)
- [ ] Final message lists: what changed, how verified, what's left

## 11. Git, CI and tooling rules for agents

- Work on a branch named `feat/m<n>-<slug>`; never force-push, never `--no-verify`. Direct commits/pushes to `main` are allowed **only with explicit user confirmation** (default workflow: PR + squash-merge).
- Use Conventional Commits and reference the milestone. Open PRs with the template; paste real `make check` output.
- Modifying `.github/workflows/*`, branch protection, `Dockerfile`, `docker-compose.prod.yml`, `Caddyfile` or `LICENSE` requires explicit user confirmation or milestone scope; explain changes clearly.
- Never read, print or commit `.env`, `.env.prod`, SSH keys or tokens. If you see a secret, stop and tell the human to rotate it.
- Running deploys, `gh repo` admin commands, or GitHub settings updates is allowed **only with explicit user confirmation** (and valid user-authenticated `gh` session; never bypass credentials).
- Once the user explicitly asks and grants permission, the agent is authorized to commit, push, open/merge PRs, verify, change, update, and test internally and externally (never force-push or `--no-verify`).
- One agent per branch. Parallel agents must use separate git worktrees.
- Keep this file under ~20 KB (some tools truncate rule files at ~24 KB); put long material in `docs/` and link it.
- Setup, IDE notes and the showcase checklist live in `DEVELOPMENT.md` — consult it before changing tooling.
- Optional skills are listed in `DEVELOPMENT.md` §10; they never override this file.
