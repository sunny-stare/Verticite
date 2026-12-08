# ADR-002: Generator & Judge LLM Providers and Local/CI Defaults

- **Status:** accepted (local/CI defaults configured; hosted prod model names selectable via env)
- **Date:** 2026-12-08

## Context

Milestones M6 and M7 require a generator LLM behind `LLMClient` (structured output + tool calling) and a different-family judge LLM for faithfulness/correctness evaluation, while keeping unit tests and CI 100% offline with zero paid API calls.

## Decision

1. **Unit tests & CI:** always use `FakeLLM` (`LLM_PROVIDER=fake`, deterministic JSON schema outputs, zero network, zero cost).
2. **Local development (available now on host):** use local **Ollama** (`ollama.exe` installed, `llama3:latest` 4.7 GB verified present) via `LLM_PROVIDER=openai_compat`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3:latest`, `LLM_API_KEY=ollama` for zero-cost end-to-end M6/M7 verification.
3. **Production / Live Demo:** use a hosted Anthropic model (`LLM_PROVIDER=anthropic`, `claude-sonnet-4-20250514` at \$3.00 / 1M input tokens and \$15.00 / 1M output tokens, or `claude-3-5-haiku-latest` at \$0.80 / 1M input tokens and \$4.00 / 1M output tokens) for generation, and a separate OpenAI-compatible vendor family (`JUDGE_PROVIDER=openai_compat`, e.g., `gpt-4o-mini` at \$0.15 / 1M input and \$0.60 / 1M output) for evaluation judging, configured purely via environment variables in `.env` / `.env.prod`.

## Consequences

- M6 can implement `LLMClient` adapters (`FakeLLM`, `AnthropicLLMClient`, `OpenAICompatLLMClient` supporting `base_url`) without hardcoding vendor lock-in or blocking on paid API keys locally.
- Every `agent_runs` and `eval_runs` row records the exact model identifier and token/cost estimate used.
