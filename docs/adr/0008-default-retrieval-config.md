# ADR-0008: Default Retrieval Configuration

- **Status:** accepted
- **Date:** 2026-12-08
- **Dataset:** `pg16-docs` `1.0.0` (SHA-256 `6dd263079257bea9cbb0b474e935d3be1db17dfbe4db8c54fc0b6d6624bc7667`, 45 answerable / 10 unanswerable questions)
- **Git SHA measured:** `4ead94d`
- **Comparison report:** [m5-retrieval-comparison.md](../results/m5-retrieval-comparison.md) ([CSV](../results/m5-retrieval-comparison.csv))

## Context

In Milestone 5 we ran 9 controlled single-factor experiments on the frozen `pg16-docs` `1.0.0` dataset against real PostgreSQL 16.16 and Qdrant v1.20.3, varying chunk size (`200`/`400`/`800`), overlap (`50`/`100`), dense embedder (`BAAI/bge-small-en-v1.5` vs `sentence-transformers/all-MiniLM-L6-v2`), retrieval mode (`dense` vs `hybrid` RRF with `Qdrant/bm25`), cross-encoder reranking (`BAAI/bge-reranker-base` off/on over top-20 prefetch), and final `k` (`5` vs `10`).

## Decision

Adopt **`hybrid_bge_small_bm25_400_50`** (`heading_aware`, `chunk_size_tokens=400`, `overlap_tokens=50`, `dense_model=BAAI/bge-small-en-v1.5`, `sparse_model=Qdrant/bm25`, `retrieval_mode=hybrid` with RRF fusion, `k_prefetch=30`, `top_k=10`, `rerank=false`) as the default retrieval configuration (`run_id`: `f691b86f-e8b9-4be6-8659-2141df136fa0`). For `/query` callers requiring `k=5`, `top_k=5` (`0234da7b-9ff2-4b59-9578-54c8004a2881`) preserves identical `R@5=0.978` and lowers `p95` to `28.3 ms`. Cross-encoder reranking remains opt-in per request (`rerank=true`).

## Rationale (Observed Measurements)

1. **Hybrid RRF beats dense-only at negligible latency cost:**
   - Dense baseline (`dense_bge_small_400_50`, run `0cbaba07-f552-4827-b12d-bc6d8412f0df`): `R@1=0.778`, `R@3=0.889`, `R@5=0.911`, `R@10=0.978`, `MRR=0.844` (95% CI `[0.751, 0.933]`), `p50=28.0 ms`, `p95=44.4 ms`.
   - Hybrid RRF (`hybrid_bge_small_bm25_400_50`, run `f691b86f-e8b9-4be6-8659-2141df136fa0`): `R@1=0.844`, `R@3=0.956`, `R@5=0.978`, `R@10=1.000`, `MRR=0.904` (95% CI `[0.828, 0.958]`), `nDCG@10=0.961`, `p50=32.0 ms`, `p95=38.0 ms`.
   - Exact-term technical identifiers (SQL keywords, GUCs, `pg_*` view names) benefit strongly from `Qdrant/bm25` fusion without adding measurable latency overhead (`p95=38.0 ms`).

2. **`BAAI/bge-small-en-v1.5` outperforms `all-MiniLM-L6-v2`:**
   - `dense_minilm_400_50` (run `d0597e7a-88da-4b2b-855b-1b83c27dc6b2`) drops `R@1` from `0.778` to `0.667` and `MRR` from `0.844` to `0.777` for only a `6 ms` `p50` speedup (`22.0 ms` vs `28.0 ms`).

3. **`heading_aware(400/50)` balances precision, context budget, and index size:**
   - `200/50` (`fa96eaee-4cff-4e2d-9fbf-7335e845d7db`): lower `R@1=0.733` and `MRR=0.826`.
   - `800/50` (`453e6291-feb6-436b-b4fe-467c6cd4ead8`): `MRR=0.867` vs `0.844`, at 2x chunk token size per retrieved passage.
   - `400/100` (`c3727880-61c3-44c1-9f08-2b7c67a7e05a`): higher `R@1=0.867` / `MRR=0.891` on dense, at higher chunk redundancy/overlap; combining `400/50` with hybrid RRF reaches `R@3=0.956`, `R@5=0.978`, `R@10=1.000`, `MRR=0.904`.

4. **Cross-encoder reranking is opt-in, off by default due to CPU latency:**
   - `hybrid_bge_small_bm25_rerank_400_50` (run `3e786c72-976b-46a6-b3ec-56436c91d0e7`, `k_prefetch=20`) achieves the highest quality (`R@1=0.933`, `R@3=0.978`, `R@5=1.000`, `MRR=0.961` CI `[0.917, 1.000]`), and `dense_bge_small_rerank_400_50` (`4e298f90-e746-46da-a0f7-f864f6c39a1e`) reaches `MRR=0.938`.
   - However, CPU inference raises `p50` latency from `32.0 ms` to `7581.0 ms` (`p95=8256.6 ms`, >200x slower), so keeping `RERANKER_ENABLED=false` (opt-in `rerank=true`) protects interactive serving budgets.

> **Metric note:** `nDCG@10` on `hybrid_bge_small_bm25_rerank_400_50` is reported as `1.004` because `retrieval_metrics.ndcg_at_k` computes binary per-chunk hits normalized by `min(len(gold_evidence), k)` without deduplicating multiple retrieved chunks that overlap the same single gold evidence span. Raw computed scores are preserved unaltered per evaluation integrity rules.
