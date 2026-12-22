| Experiment | Run ID | Git | Chunking | Dense | Sparse | Mode | Rerank | k | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@k | p50 (ms) | p95 (ms) |
|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_dense_bge_small_400_50 | `3c54ee92` | `unknown` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | - | dense | no | 5 | 0.644 | 0.711 | 0.733 | - | 0.680 | 0.685 | 7106.0 | 55004.3 |
| agent_hybrid_bge_small_400_50 | `cedfc4ee` | `16db5cd` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | no | 5 | 0.867 | 0.933 | 0.956 | - | 0.902 | 0.907 | 8478.0 | 29763.9 |

## Answer Quality, Citations, Abstention & Cost

| Experiment | Run ID | Git | Mode | Faithfulness (95% CI) | Cit. Prec (95% CI) | Cit. Cov (95% CI) | Correctness (95% CI) | Unans. Abstain | False Abstain | p95 (ms) | $/query |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_dense_bge_small_400_50 | `3c54ee92` | `unknown` | full_pipeline | 0.859 [0.750, 0.964] | 0.778 [0.618, 0.889] | 0.679 [0.522, 0.849] | 1.000 [1.000, 1.000] | 1.000 | 0.644 | 55004.3 | $0.0386 |
| agent_hybrid_bge_small_400_50 | `cedfc4ee` | `16db5cd` | full_pipeline | 0.863 [0.777, 0.933] | 0.884 [0.789, 0.961] | 0.623 [0.516, 0.725] | 1.000 [1.000, 1.000] | 1.000 | 0.311 | 29763.9 | $0.0453 |

> Notes: Real 55-question `pg16-docs` (37 HTML pages, 163 indexed chunks) evaluation run on AWS EC2 (`m7i-flex.large`) using `nvidia/nemotron-3.5-lightning-30b-a3b` (NVIDIA NIM generator, `enable_thinking=False`) and `gemini-3.5-flash-lite` (Google Gemini separate judge family) with `generate-v3`. `nDCG@k` reports `nDCG@5` (matches `k_values: [1, 3, 5]`). `$/query` reflects conservative unknown-model fallback pricing (`$5/$20` per 1M tokens) for NVIDIA NIM calls. `agent_hybrid_bge_small_400_50` (`cedfc4ee`, `16db5cd`) ran with `entailment_check=True` and completed `55/55` with `0` errors (`31/45` answered, `100%` correctness, `false_abstain` down from `0.444` → `0.311`, `faithfulness` up from `0.797` → `0.863`). `agent_dense_bge_small_400_50` (`3c54ee92`, baseline) included `8/55` Gemini `429` timeouts at the 55s cap. `agent_hybrid_strict_abstain_400_50` and `agent_hybrid_bge_small_rerank_400_50` are pending next run.
