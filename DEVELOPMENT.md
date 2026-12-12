# Developing and running Verticite

To try the sample corpus, start with the [local walkthrough](README.md#run-the-api-locally). This guide covers contributor tooling, CI, and deployment configuration. Repository protection and deployment setup are maintainer tasks.

## 1. Stack & Tooling Choices

| Area | Choice | Rationale |
|---|---|---|
| Language / env | Python 3.12 + **uv** (`uv.lock` committed) | Fast, reproducible installs; single tool for venv and dependencies |
| Quality gates | **ruff** + **mypy --strict** + pytest + import-linter | Enforced identically locally, in pre-commit, and in CI (`make check`) |
| Git workflow | Trunk-based: short-lived feature branches → PR → squash merge to `main` | Clean linear history |
| CI/CD | **GitHub Actions**: quality and security run in parallel, then integration and Docker run after quality passes; image to **GHCR** on `v*.*.*` tags | Native container publishing and automated checks |
| Supply chain | Dependabot, `pip-audit`, **gitleaks** (pre-commit + CI), GitHub secret scanning + push protection | Prevents leaked keys and vulnerable dependencies |
| Demo hosting | **Single VPS + Docker Compose + Caddy (auto-HTTPS)** deployed via GitHub Actions | Predictable latency, no cold starts, hosts Postgres + Qdrant + API together |
| Dev container | `.devcontainer/` + `.vscode/` | Reproducible editor and Codespaces setup |
| LLM provider (ADR-002) | **Generator: Anthropic API** behind `LLMClient`. **Judge: OpenAI-compatible endpoint** (different vendor family). Tests/CI: `FakeLLM`. Local dev: optional Ollama | Different-family judge reduces self-preference bias; Protocol keeps providers swappable |
| Corpus (D-01) | **PostgreSQL 16 official documentation subset** (PostgreSQL License) | Stable, verifiable ground truth |
| Vector store | Qdrant (ADR-001) | Native dense+sparse hybrid search and payload filtering |

## 2. Prerequisites

| Tool | Check |
|---|---|
| Git ≥ 2.40 | `git --version` |
| Docker + Compose v2 | `docker compose version` |
| uv | `uv --version` |
| GitHub CLI | `gh auth login` |
| make | `make --version` |

## 3. Repository & CI Setup

```bash
# Enable secret scanning & Dependabot alerts
gh api -X PATCH repos/OWNER/Verticite \
  -F 'security_and_analysis[secret_scanning][status]=enabled' \
  -F 'security_and_analysis[secret_scanning_push_protection][status]=enabled'
gh api -X PUT repos/OWNER/Verticite/vulnerability-alerts

# Protect main: PRs only, CI must pass
gh api -X PUT repos/OWNER/Verticite/branches/main/protection --input - <<'JSON'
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

## 4. Local Run

```bash
cp .env.example .env     # leave provider keys empty for fake adapters in tests
make setup               # uv sync + pre-commit hooks
make check               # lint + typecheck + unit tests
make up                  # docker compose up --build (API :8000, docs at /docs, Qdrant :6333)
```

## 5. Deploy the Demo

**Target host:** Ubuntu 24.04 VPS with **≥ 4 GB RAM, 2 vCPU, 30 GB disk** (embedding model + Qdrant + Postgres).

1. Point a DNS `A` record (e.g. `demo.<your-domain>`) at the VM.
2. Install Docker on the VM and prepare `/opt/app`: `sudo mkdir -p /opt/app && sudo chown $USER /opt/app`.
3. Copy `docker-compose.prod.yml` and `Caddyfile` to `/opt/app/`; create `/opt/app/.env.prod` from `.env.example` with strong DB credentials, `DOMAIN=demo.<your-domain>`, and provider keys with spend limits.
4. Add `DEPLOY_HOST`, `DEPLOY_USER`, and `DEPLOY_SSH_KEY` to GitHub Actions secrets.
5. Tag and push a release (`git tag v1.0.0 && git push --tags`) to publish the GHCR image.
6. Trigger **Deploy demo** in GitHub Actions to pull, restart, and run `alembic upgrade head`.
7. Verify `https://demo.<your-domain>/api/v1/health/ready`.

### Public Demo Protections
- `QUERY_DAILY_BUDGET_USD` hard cap enforced in code (returns 429 when exceeded).
- Per-IP rate limiting on `/api/v1/query`, query length cap, and `top_k` bounds.
- `DEMO_READ_ONLY=true` disables ingestion, evaluation launch, and approval mutations.
- Canned-examples fallback for pre-recorded queries when budget is exhausted.

## 6. Release Checklist

- [ ] `README.md` value prop, architecture diagram, quickstart, and generated results with run IDs + git SHA
- [ ] `docs/diagrams/` architecture/ingestion/deployment diagrams and `docs/adr/` ADRs
- [ ] Reproducible quickstart verified on a clean clone (`make up` → `/api/v1/query`)
- [ ] CI green on `main`; branch protection, Dependabot, and secret scanning enabled; `gitleaks` clean
- [ ] Evaluation dataset + controlled experiment comparison table + `docs/failure-cases.md`
- [ ] Tagged `v1.0.0` release with release notes

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `make check` passes locally but CI fails | Run `uv sync --frozen` and re-run; commit `uv.lock` if changed |
| Integration tests cannot start containers | Ensure Docker daemon is running (enable WSL integration on Windows) |
| `mypy` errors differ in IDE | Point IDE Python interpreter to `.venv` |
| Pre-commit blocks a commit with gitleaks | Remove the secret, rotate it, and never bypass with `--no-verify` |
