# DEVELOPMENT.md — Build, run and ship the Agentic RAG Knowledge Assistant as a GitHub showcase

This is the operational runbook: environment, IDE setup for each agentic tool, GitHub setup, CI/CD,
deployment and the showcase checklist. Design lives in `ARCHITECTURE.md`, rules in `AGENTS.md`,
work breakdown in `PLAN.md`.

## 1. Build options chosen (and why)

| Area | Choice | Why this over the alternatives |
|---|---|---|
| Language / env | Python 3.12 + **uv** (lockfile committed) | Fast, reproducible installs; one tool for venv, deps, run. Poetry/pip-tools are fine but slower to onboard |
| Quality gates | **ruff** + **mypy --strict** + pytest + import-linter | Same commands locally, in pre-commit and in CI (`make check`) |
| Git workflow | Trunk-based: short-lived branches `feat/m<n>-<slug>` → PR → squash merge to `main` | Clean history that reads as a build log; each PR maps to a PLAN.md milestone |
| CI/CD | **GitHub Actions**: quality → integration → security → docker; image to **GHCR** on `v*.*.*` tags | Free for public repos, zero extra accounts |
| Supply chain | Dependabot, `pip-audit`, **gitleaks** (pre-commit + CI), GitHub secret scanning + push protection | A showcase repo gets read by recruiters *and* scanners — a leaked key is the fastest way to lose credibility |
| Demo hosting | **One small VPS + Docker Compose + Caddy (auto-HTTPS)** deployed from GitHub Actions | Always on (no cold starts), runs Postgres , Qdrant on one host, costs roughly $5–15/month (check current provider pricing), and mirrors `docker compose up` locally. Zero-cost fallbacks in §7 |
| Dev environment portability | **Dev Container** (`.devcontainer/`) + `.vscode/` shared config | One setup for VS Code, Cursor, Antigravity, Codespaces |
| Agent instructions | `AGENTS.md` (+ `CLAUDE.md` = `@AGENTS.md`) | AGENTS.md is read automatically by Codex, Antigravity and most other agentic IDEs |
| LLM provider (ADR-002) | **Generator: a hosted LLM via the Anthropic API** (structured output / tool calling) behind the `LLMClient` Protocol. **Judge: a model from a different vendor family** via an OpenAI-compatible endpoint. CI/dev: `FakeLLM`. Optional local model through Ollama for free experimentation | Different-family judge reduces self-preference bias in faithfulness/correctness scoring; the Protocol keeps providers swappable. Verify current model names/prices when you start M6 and record them in the ADR |
| Corpus (D-01) | **PostgreSQL 16 official documentation subset** (permissive licence, verifiable answers) | Narrow, stable, well-structured and easy to write unambiguous gold questions for. Change only before M2 |
| Vector store | Qdrant (ADR-001) | Hybrid + metadata filters built in |

## 2. Prerequisites (once per machine)

| Tool | Install | Check |
|---|---|---|
| Git ≥ 2.40 | your OS package manager | `git --version` |
| Docker (Desktop or Engine) + Compose v2 | docs.docker.com | `docker compose version` |
| uv | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (or `brew install uv`) | `uv --version` |
| GitHub CLI | `brew install gh` / winget / apt | `gh auth login` |
| make | preinstalled on macOS/Linux; Windows: use WSL2 (recommended) | `make --version` |

Windows: do all work **inside WSL2** (clone into the Linux filesystem, not `/mnt/c`), and open the folder from your IDE through its WSL integration.

## 3. One-time GitHub setup

Do this at the start of M1. Replace `OWNER` with your GitHub username.

```bash
# 3.1 Create the repo from this folder and push
cd agentic-rag-assistant
git init -b main
git add . && git commit -m "chore: initial scaffold, design docs and plan"
gh repo create OWNER/agentic-rag-assistant --public --source=. --remote=origin --push \
  --description "Agentic RAG assistant with cited answers, abstention and an evaluation harness (FastAPI, LangGraph, Qdrant)"
gh repo edit OWNER/agentic-rag-assistant --add-topic python --add-topic fastapi --add-topic llm \
  --add-topic rag --add-topic langgraph --add-topic qdrant --add-topic retrieval --add-topic evaluation --enable-issues --delete-branch-on-merge --enable-squash-merge \
  --enable-merge-commit=false --enable-rebase-merge=false

# 3.2 Security features (free on public repos)
gh api -X PATCH repos/OWNER/agentic-rag-assistant \
  -F 'security_and_analysis[secret_scanning][status]=enabled' \
  -F 'security_and_analysis[secret_scanning_push_protection][status]=enabled'
gh api -X PUT repos/OWNER/agentic-rag-assistant/vulnerability-alerts          # Dependabot alerts

# 3.3 Protect main: PRs only, CI must pass (run AFTER the first CI run so check names exist)
gh api -X PUT repos/OWNER/agentic-rag-assistant/branches/main/protection --input - <<'JSON'
{
  "required_status_checks": { "strict": true, "contexts": ["quality", "integration", "security", "docker"] },
  "enforce_admins": false,
  "required_pull_request_reviews": null,
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false
}
JSON
```

Then in the GitHub web UI: **Settings → Environments → New environment `demo`** (add yourself as a required reviewer),
and **Settings → Social preview** (upload a 1280×640 image after M8). Pin the repository on your profile.
Fill `<your-username>` placeholders in `README.md` badges.

Commit conventions: `feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`; reference the milestone (`feat(M3): …`).

## 4. Local run

```bash
cp .env.example .env     # leave provider keys empty to use fake adapters/LLM
make setup               # uv sync + pre-commit hooks
make check               # must be green on a fresh clone
make up                  # docker compose up --build  (API :8000, docs at /docs, Qdrant on :6333)
```

## 5. IDE / agent setup

All tools below read **`AGENTS.md` at the repo root automatically** — you do not paste rules into chat.
Every tool gets the same starting prompt (§6). Keep one agent session per milestone; start a **fresh session** for the next one.

### 5.1 VS Code (baseline for the rest)
1. `File → Open Folder…` on the repo. Accept **"Install recommended extensions"** (from `.vscode/extensions.json`: Python, Ruff, mypy, Docker, TOML/YAML, GitHub Actions).
2. `Ctrl/Cmd+Shift+P → Python: Select Interpreter → .venv` (created by `make setup`).
3. Or `Dev Containers: Reopen in Container` for a fully reproducible setup (needs Docker).
4. Run/debug: **Run and Debug → "API (uvicorn, reload)"**; run `make check` from **Terminal → Run Task**.
5. Format-on-save and import sorting are preconfigured via Ruff. mypy runs through the mypy extension (strict).

### 5.2 Cursor
1. Open the folder (it is a VS Code fork — `.vscode/` settings apply). Install the recommended extensions.
2. `AGENTS.md` at the repo root is picked up as project rules. Use **Agent mode** with the §6 prompt; commit after each green milestone step.
3. If Microsoft's Pylance is unavailable in your build, rely on Cursor's bundled Python language server; **`make typecheck` (mypy) remains the source of truth**.

### 5.3 Google Antigravity
1. Open the repo folder as the workspace (VS Code-based; `.vscode/` applies).
2. Antigravity loads **`AGENTS.md` / `GEMINI.md` from the workspace root as always-on rules** (no frontmatter needed). Limits per the Antigravity docs: each rule file is truncated above **24,000 bytes** and always-on rules share a ~20,000-token budget — keep `AGENTS.md` lean (it is ~9 KB) and put long material in `docs/`. Rules in subfolders below the workspace root are not loaded.
3. Start an agent in the **Agent Manager** with the §6 prompt, scoped to one milestone. Review its plan/artifacts before it edits files; require `make check` output in its final message.
4. If an extension (e.g. Ruff) is missing from the extension registry your build uses, install the `ruff` binary through uv (already a dev dependency) and run `make format` — CI and pre-commit enforce the same rules regardless of editor.

### 5.4 OpenAI Codex (CLI and IDE extension)
1. CLI: install per the current Codex docs (npm or Homebrew), `cd` into the repo, run `codex`. IDE: install the **Codex** extension in VS Code/Cursor/Antigravity and sign in.
2. Codex reads `AGENTS.md` from the repo root (and any `AGENTS.md` in directories along the path; a global `~/.codex/AGENTS.md` is also read). Content is size-capped by default — another reason to keep it concise.
3. Use an approval mode that asks before running unsandboxed commands or touching the network; allow `make check`, `uv run pytest`, and `git status/diff`. Do **not** grant it permission to push to `main`.
4. For parallel work use separate git worktrees (`git worktree add ../wt-m3 -b feat/m3-adapters`) — one agent per milestone branch, never two agents on the same branch.

### 5.5 Claude Code
1. `cd` into the repo and run `claude`. `CLAUDE.md` contains `@AGENTS.md`, which imports the same rules.
2. Use plan mode for the milestone plan, then implement; run `/review` or a fresh session as a second reviewer before merging.

### 5.6 JetBrains (PyCharm)
Open the folder; set the interpreter to `.venv`; enable **Ruff** (Settings → Tools → Ruff) and the Docker plugin; add run configs that mirror `.vscode/launch.json`. JetBrains AI/Junie also reads `AGENTS.md`.

### 5.7 GitHub Codespaces
Repository → **Code → Codespaces → Create**. The dev container runs `make setup` automatically; ports 8000/8501/6333 are forwarded.

## 6. The agent loop (same in every IDE)

For **each** milestone in `PLAN.md`:

1. `git switch -c feat/m<n>-<slug>`
2. Paste this prompt into a **fresh** agent session:
   > Read AGENTS.md, ARCHITECTURE.md and PLAN.md. We are on milestone **M<n>**. Restate its acceptance criteria and list the files you will create or change. Wait for my "go" — then implement the smallest vertical slice first, with tests. Do not touch other milestones. Finish only when `make check` (and `make test-int` if DB/API changed) is green, and report the exact results.
3. Review the plan; say "go". Review the diff yourself — you must be able to explain every design decision (the build plan's rule before listing a skill on a resume).
4. Commit in small steps; push; open a PR (template auto-fills); wait for CI; squash-merge.
5. Tick the milestone in `PLAN.md` and append one line to its session log.
6. Close the session. Start the next milestone fresh (small context = fewer hallucinations).

Review heuristics for agent output: search for `Any`, `# type: ignore`, bare `except`, inline prompts, hard-coded keys, tests without assertions, and metrics numbers typed by hand.

## 7. Deploy the demo (do this in the last milestone, then record the steps that worked)

**Recommended: single VPS.** Needs **≥ 4 GB RAM, 2 vCPU, 30 GB disk** (embedding model + Qdrant + Postgres); the image should bake or cache the embedding model weights..

1. Create an Ubuntu 24.04 VM with a provider of your choice; point a DNS `A` record (e.g. `demo.<your-domain>`) at it. A free subdomain service works if you have no domain.
2. On the VM: install Docker (`curl -fsSL https://get.docker.com | sh`), `sudo mkdir -p /opt/app && sudo chown $USER /opt/app`.
3. Copy `docker-compose.prod.yml` and `Caddyfile` to `/opt/app/`; create `/opt/app/.env.prod` (copy `.env.example`; set strong DB password, `DOMAIN=demo.<your-domain>`, provider keys with **provider-side spend limits**).
4. GitHub → **Settings → Secrets and variables → Actions**: add `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` (a dedicated deploy key, not your personal key).
5. Release: `git tag v0.1.0 && git push --tags` → `release.yml` publishes `ghcr.io/OWNER/agentic-rag-assistant:0.1.0` (set the package visibility to **public** once in GitHub → Packages).
6. Actions → **Deploy demo** → enter `0.1.0` → approve the `demo` environment → the workflow pulls the image, restarts the stack and runs migrations.
7. Verify `https://demo.<your-domain>/api/v1/health/ready` (or `/health/ready`), then paste the URL into the README.

Zero-cost fallbacks (trade-offs, per a provider free-tier comparison checked 2026-12-02 — re-check before relying on them): **Render** free web service sleeps after ~15 min idle and its free Postgres expires after 30 days; **Google Cloud Run** has a free monthly allowance but needs a card and has no Postgres; **Fly.io** has no real free tier without a card. Prefer the VPS for something recruiters will click.

### Demo safety (mandatory before the URL goes public)
- `QUERY_DAILY_BUDGET_USD` hard cap enforced in code: when exceeded, `/query` returns a friendly 429 and the UI/README explain the demo is rate-limited. Also set a **spend limit at the provider**.
- Rate limit `/query` per IP (e.g. 10/min), cap query length and `top_k`, no conversation persistence beyond traces; a banner states that queries are logged for debugging.
- `DEMO_READ_ONLY=true`: ingestion, evaluation launch and approvals endpoints are disabled; the corpus is pre-ingested.
- Provide a **canned-examples** mode (pre-recorded answers with traces) so the demo works even when the budget is exhausted.
- Treat user queries as untrusted; prompt-injection tests must be green in CI.

## 8. Showcase checklist (maps to the "evidence to publish" lists in the build plan)

**Repository**
- [ ] README top screen: one-line value prop, live demo link, 2-minute video, CI badge, 3 key results (from generated reports)
- [ ] Architecture diagram (`docs/diagrams/`), ADRs in `docs/adr/`, OpenAPI at `/docs`
- [ ] Screenshots/GIF in `docs/images/` and embedded in README
- [ ] Results section generated by script with run ids + git SHA; limitations and known failure cases written honestly
- [ ] Reproducible quickstart verified on a **clean clone** (ideally a clean machine/Codespace)
- [ ] CI green on `main`; branch protection on; Dependabot + secret scanning on; zero secrets in history (`gitleaks detect`)
- [ ] Tagged release `v1.0.0` with release notes (what it does, results table, known limits)
- [ ] Repo description, topics, pinned on profile, social preview image
- [ ] Issues/PRs show the build history (PRs per milestone) — do not squash the whole project into one commit
- [ ] Evaluation dataset (50–100 questions, ≥15% unanswerable) published with its authoring protocol and version hash
- [ ] Experiment table (chunk size, embedder, hybrid, rerank) generated from `eval_runs`, with p95 latency and cost/query
- [ ] `docs/failure-cases.md` with ≥10 real failures and run ids; trace screenshot of one answered and one abstained query

**Resume (only after the above)**
- [ ] Replace each `[N]`/`[verified …]` placeholder from the build plan with a number from the generated report
- [ ] Be ready to explain: schema choices, why each library, how evaluation works, what failed, what you would do next
- [ ] Link the repo and live demo; keep the demo up (or note "demo on request")

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `make check` passes locally but CI fails | You are on a different Python/lock state: `uv sync --frozen` and re-run; commit `uv.lock` changes |
| Integration tests can't start containers | Docker not running / not accessible from WSL: enable WSL integration in Docker Desktop |
| mypy errors only in the IDE | IDE using wrong interpreter: re-select `.venv` |
| Agent ignores rules | Start a fresh session; confirm `AGENTS.md` is at the **repo root**; keep it under the tool's size limits |
| Agent drifts into later milestones | Re-state "M<n> only"; reject the PR section that is out of scope; add to the parking lot |
| Pre-commit blocks a commit with gitleaks | Remove the secret, rotate it, and never bypass with `--no-verify` |

## 10. Agent skills (optional, keep the set small)

Skills come from [ComposioHQ/awesome-claude-skills](https://github.com/ComposioHQ/awesome-claude-skills)
(list reviewed 2026-12-07). Most entries are community-hosted external links.

**Rules before installing any skill**
1. Read its `SKILL.md` first — a skill is instructions your agent will follow, including shell commands.
2. Pin it to a commit; do not track `main`.
3. Install at most ~6 (every installed skill adds description text to each session).
4. **`AGENTS.md` always wins.** Ignore any skill step that pushes to `main`, skips tests, edits CI/branch protection, or reads secrets.
5. Install paths differ by tool; confirm yours in the tool's docs (Claude Code and Antigravity document skill support; verify Codex/Cursor before relying on it).

**Core set**

| Skill | Use in this build |
|---|---|
| `test-driven-development` | Enforces "failing test first" and "tests for every service"; ideal for the retrieval metrics (Recall@k, MRR, nDCG), chunk-offset logic and the citation validator |
| `test-fixing` | Fix a red `make check` / CI run without drifting into unrelated changes |
| `using-git-worktrees` | One worktree per milestone branch for parallel agents (§5.4) |
| `finishing-a-development-branch` | End-of-milestone routine: check → PR → merge → tick `PLAN.md` |
| `changelog-generator` | Build `v1.0.0` release notes from Conventional Commits |

**Situational**

| Skill | Use when |
|---|---|
| `postgres` (read-only SQL) | Inspecting `agent_runs` / `eval_results` in your **local** DB only — never the demo DB |
| `pdf` | Creating small PDF fixtures for ingestion tests |
| `root-cause-tracing` | Debugging deep failures in the agent graph (routing, retries, approval resume) and ingestion |
| `prompt-engineering` | Writing and reviewing prompts kept in versioned files |
| `software-architecture` | Reviewing layering only — watch for over-engineering |
| `brainstorming` | Pre-M1 decisions (scope, metrics, taxonomy/corpus) |
| `subagent-driven-development` | A milestone that splits into independent tasks with review checkpoints |
| `skill-creator` | Writing your own small skills (e.g. "start milestone session", "write ADR") |
| `Tailored Resume Generator` | Last step only, from **generated** results (`PLAN.md` final milestone) |

**Do not install**
- Composio `*-automation` skills and `Connect` (third-party account + credentials) — use the `gh` CLI and this runbook.
- `git-pushing` — conflicts with `AGENTS.md` §11 (agents never push to `main`).
- `langsmith-fetch` — tracing here is DB traces + optional Langfuse, not LangSmith.
- `mcp-builder`, `artifacts-builder`, D3, media/brand skills, security/forensics skills — not part of this stack.
