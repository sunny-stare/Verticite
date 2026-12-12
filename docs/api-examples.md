# API Examples (`curl` + JSON)

All endpoints are served under `/api/v1` with `X-Request-ID` tracing and RFC 9457 `application/problem+json` error payloads.

## 1. Health Checks

```bash
curl -s http://localhost:8000/api/v1/health/live
# {"status":"ok"}

curl -s http://localhost:8000/api/v1/health/ready
# {"status":"ok","checks":{"postgres":"ok","qdrant":"ok"}}
```

## 2. Ingest Corpus (`POST /api/v1/ingest`)

```bash
curl -s -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "corpus": "pg16-docs",
    "chunking": {"strategy": "heading_aware", "chunk_size_tokens": 400, "overlap_tokens": 50},
    "rebuild": false
  }'
```

Response (`202 Accepted`):
```json
{"job_id": "2c8c9c1a-4b23-4d9f-9d1a-0f8c1d7e2a11"}
```

## 3. Retrieve Passages (`POST /api/v1/retrieve`)

```bash
curl -s -X POST http://localhost:8000/api/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "When does PostgreSQL choose a bitmap scan over an index scan?",
    "top_k": 3,
    "mode": "hybrid",
    "rerank": false
  }'
```

## 4. Query Grounded Agent (`POST /api/v1/query`)

```bash
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "When does PostgreSQL choose a bitmap scan over an index scan?",
    "options": {"top_k": 5, "mode": "hybrid", "rerank": false}
  }'
```

Illustrative response (`200 OK`):
```json
{
  "run_id": "9b44a1c0-3b1e-4a7d-9b22-1c2d3e4f5a6b",
  "status": "answered",
  "answer": "PostgreSQL uses a bitmap index scan when the number of matching rows is intermediate between a plain index scan and a sequential scan [1].",
  "citations": [
    {
      "marker": 1,
      "chunk_id": "00000000-0000-4000-8000-000000000201",
      "document_title": "11.5. Combining Multiple Indexes",
      "source_uri": "https://www.postgresql.org/docs/16/indexes-bitmap-scans.html",
      "section_path": ["Chapter 11. Indexes", "11.5. Combining Multiple Indexes"],
      "page": null,
      "quote": "A bitmap index scan is intermediate between a plain index scan and a sequential scan."
    }
  ],
  "followup_question": null,
  "abstain_reason": null,
  "pending_approval": null,
  "usage": {"latency_ms": 142, "input_tokens": 512, "output_tokens": 94, "cost_usd": 0.0029}
}
```

## 5. Approve/Reject Consequential Tool (`POST /api/v1/approvals/{tool_call_id}`)

```bash
curl -s -X POST http://localhost:8000/api/v1/approvals/11111111-2222-4333-8444-555555555555 \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "decided_by": "operator"}'
```

## 6. Launch & Inspect Evaluation Run (`POST /api/v1/evals/runs`, `GET /api/v1/evals/runs/{run_id}`)

```bash
curl -s -X POST http://localhost:8000/api/v1/evals/runs \
  -H "Content-Type: application/json" \
  -d '{"experiment_path": "eval/experiments/hybrid_bge_small_bm25_400_50.yaml", "mode": "retrieval"}'
# 202 Accepted: {"run_id": "...", "status": "running"}

read -r -p "Evaluation run ID: " run_id
curl -s "http://localhost:8000/api/v1/evals/runs/$run_id"
```
