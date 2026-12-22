# Verticite

[![CI](https://github.com/sunny-stare/Verticite/actions/workflows/ci.yml/badge.svg)](https://github.com/sunny-stare/Verticite/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)
[![MIT License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Verticite is a Python API for asking questions about the PostgreSQL 16 documentation. It searches for evidence, drafts an answer, and checks that each quoted passage appears in its cited source. When the available passages are insufficient, the agent can refine its search, ask for clarification, or abstain.

For example, the sample corpus contains evidence for the question “Which queries can a B-tree index handle?” in the passage “B-tree indexes handle equality and range queries on sortable data types.” The citation check verifies that quotation against the retrieved passage. [Sample document](tests/fixtures/docs/pg_sample/raw/indexes.md) · [Citation validator](src/groundrag/agent/citation_validator.py)

[Live demo API](https://65-1-252-233.sslip.io/docs) · [Readiness check](https://65-1-252-233.sslip.io/api/v1/health/ready) · [System diagram](docs/diagrams/architecture.md) · [API examples](docs/api-examples.md) · [Run locally](#run-the-api-locally)

## Live demo (AWS EC2 `ap-south-1`)

Deployed behind Caddy (auto-HTTPS) on `https://65-1-252-233.sslip.io` with `DEMO_READ_ONLY=true`, `AUTH_REQUIRED=true` (`401` without `X-API-Key`), `INGEST_EXECUTION_MODE=worker` (standalone Postgres `FOR UPDATE SKIP LOCKED` worker), `CITATION_ENTAILMENT_CHECK=true`, and conservative pricing fallback.

- **Generator**: Groq `openai/gpt-oss-120b` (OpenAI-compatible)
- **Judge / Tier 2 entailment verifier**: Google Gemini `gemini-3.5-flash-lite` (separate model family)
- **Verified warm live runs** (hybrid BGE + BM25, `pg_sample` indexed via standalone worker):
  - In-scope query (`Which queries can a B-tree index handle?`): `2,437 ms`, `$0.00093`, cleanly abstained (`citation_validation_failed`) when generator omitted inline `[1]` marker in prose (`run_id`: `47f75115-c135-4765-b8d7-c90f57c5ad58`).
  - Out-of-scope query (`How do I configure Redis cluster sharding?`): `439 ms`, `$0.000111`, real LLM abstention (`out_of_scope`, `run_id`: `519d4113-bd96-41eb-91ed-567609dbee14`).
- Inspect any trace directly: `https://65-1-252-233.sslip.io/api/v1/runs/519d4113-bd96-41eb-91ed-567609dbee14/trace`.

## Retrieval results

On the 45 answerable questions in the PostgreSQL 16 benchmark, hybrid search returned relevant evidence in the first five results for 44 questions. CPU reranking found evidence for all 45, but increased p95 retrieval latency from 38 ms to over eight seconds.

| Retrieval method | Recall@1 | Recall@5 | p95 retrieval latency |
| --- | ---: | ---: | ---: |
| Dense BGE | 77.8% | 91.1% | 44.4 ms |
| BGE + BM25 (agent default) | 84.4% | 97.8% | 38.0 ms |
| BGE + BM25 + cross-encoder reranking | 93.3% | 100% | 8,256.6 ms |

The benchmark pairs questions with source passages labeled before retrieval tuning. These recorded runs used real embeddings, 400-token chunks with 50-token overlap, and ten results per query at commit `4ead94d`. [Evaluation dataset](eval/datasets/pg16-docs/1.0.0/README.md) · [Full retrieval comparison](docs/results/m5-retrieval-comparison.md) · [Retrieval configuration decision](docs/adr/0008-default-retrieval-config.md)

The live full-pipeline agent benchmark (`pg16-docs` 37-page corpus, 55 questions: 45 answerable + 10 unanswerable) ran on AWS EC2 with `nvidia/nemotron-3.5-lightning-30b-a3b` (generator, NVIDIA NIM) and `gemini-3.5-flash-lite` (separate judge family, Google Gemini) using `generate-v3`:

| Agent config | R@5 | MRR | Faithfulness (95% CI) | Correctness (95% CI) | Unans. Abstain | False Abstain | p50 / p95 (ms) | $/query* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense BGE (`3c54ee92`)** | 73.3% | 0.680 | 0.859 [0.750, 0.964] | 1.000 [1.000, 1.000] | 100.0% | 64.4% | 7,106 / 55,004 | $0.0386 |
| Hybrid BGE + BM25 (`4fc54f37`, entailment) | 88.9% | 0.813 | 0.886 [0.812, 0.955] | 1.000 [1.000, 1.000] | 100.0% | 26.7% | 11,481 / 62,397 | $0.0424 |

\*Conservative unknown-model fallback pricing (`$5/$20` per 1M tokens) applied to NVIDIA NIM generator calls; actual hosted cost is lower. \*\*`dense` baseline included `8/55` Gemini `429` timeouts; `hybrid` (`4fc54f37`, `acf52e5`, `entailment_check=true`) included `3/55` transient `ReadTimeout`s (`pg16-10/23/45`) that scored `0.0` in `R@5` (clean retrieval from `cedfc4ee` was `R@5=95.6%`, `MRR=0.902`, `nDCG@5=0.907`). `33/33` answered correct. `strict_abstain` and `rerank` agent configs are pending next run. [Agent comparison](docs/results/m8-agent-comparison.md) · [Documented failure cases](docs/failure-cases.md)

## How an answer is built

1. **Index the documents.** GroundRAG parses HTML, Markdown, and text-based PDFs, splits them into passages, and records source offsets so citations can point back to the text.
2. **Find evidence.** Qdrant combines dense embeddings with BM25 keyword matches, so queries can match both paraphrases and exact SQL terms. The LangGraph agent grades the retrieved passages and can rewrite the query within a bounded retry budget.
3. **Check the answer.** The citation validator resolves numbered references and checks quoted text against the cited passage after normalizing whitespace. The agent can also call a calculator or look up a document. The sample ticket tool pauses for human approval and returns a simulated ticket ID.

The [LangGraph workflow](src/groundrag/agent/graph.py) defines the routing decisions. The [approval tests](tests/unit/test_approval_flow.py) exercise the pause and resume path, and the [architecture guide](ARCHITECTURE.md) describes how FastAPI, PostgreSQL, and Qdrant fit together.

## Run the API locally

With Git and Docker Compose installed, run these commands in a Bash-compatible shell.

~~~bash
git clone https://github.com/sunny-stare/Verticite.git
cd Verticite
sed -e 's/^LLM_PROVIDER=.*/LLM_PROVIDER=fake/' \
    -e 's/^EMBEDDING_MODEL=.*/EMBEDDING_MODEL=fake/' .env.example > .env
docker compose up --build -d
curl --fail --retry 30 --retry-connrefused --retry-delay 2 http://localhost:8000/api/v1/health/ready
~~~

Once the API, PostgreSQL, and Qdrant are ready, open the [interactive API docs](http://localhost:8000/docs). This walkthrough uses deterministic models for a credential-free run. For live answers, choose the generator provider, model, and credentials in `.env` and restore the embedding model from `.env.example` before starting Compose and indexing the corpus.

To try ingestion with the small corpus included in the repository, copy it into the running API container and submit a job.

~~~bash
docker compose cp tests/fixtures/docs/pg_sample api:/app/corpora/pg_sample
curl --fail http://localhost:8000/api/v1/ingest \
  -H 'Content-Type: application/json' \
  -d '{"corpus":"pg_sample"}'
~~~

Poll `GET /api/v1/ingest/{job_id}` with the returned ID and wait for `completed` before querying. The sample includes a deliberately damaged PDF for exercising parser errors. For the larger benchmark corpus, the repository includes a [37-page source manifest](corpora/pg16-docs/manifest.json). Supply the listed HTML files under `/app/corpora/pg16-docs/raw/` in the running container before following the [PostgreSQL query examples](docs/api-examples.md).

## Development

With Python 3.12, uv, and Make installed, run `make setup` to install dependencies and Git hooks. Run `make check` for linting, import contracts, type checking, and unit tests. Docker-backed integration tests run with `make test-int`.

[Development guide](DEVELOPMENT.md) · [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md)

Verticite is distributed under the [MIT License](LICENSE). The PostgreSQL documentation is distributed under the [PostgreSQL License](https://www.postgresql.org/about/licence/).
