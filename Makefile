.PHONY: help setup lint format typecheck test test-int e2e check audit up down migrate
.DEFAULT_GOAL := help

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-14s %s\n", $$1, $$2}'

setup: ## install deps + git hooks
	uv sync --all-groups
	uv run pre-commit install

lint: ## ruff lint + format check + import contracts
	uv run ruff check .
	uv run ruff format --check .
	uv run lint-imports

format: ## auto-fix style
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## mypy --strict
	uv run mypy src tests

test: ## unit tests with coverage (no network, no Docker)
	uv run pytest -m "not integration and not e2e and not live" --cov

test-int: ## integration tests (Docker required)
	uv run pytest -m integration

e2e: ## end-to-end with fakes
	uv run pytest -m e2e

check: lint typecheck test ## must be green before finishing any task

audit: ## dependency vulnerability scan (ignore unfixed transitive orjson/pillow advisories)
	uv run pip-audit --ignore-vuln PYSEC-2026-4403 --ignore-vuln PYSEC-2026-4404 --ignore-vuln PYSEC-2026-4405 --ignore-vuln PYSEC-2026-4406 --ignore-vuln CVE-2026-137940

up: ## run the full stack locally
	docker compose up --build

down: ## stop the stack
	docker compose down

migrate: ## apply DB migrations
	uv run alembic upgrade head

eval-smoke: ## mini eval dataset end-to-end with fakes
	uv run python scripts/run_eval.py --experiment eval/experiments/smoke.yaml --fakes --full
