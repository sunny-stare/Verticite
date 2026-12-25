| Experiment | Run ID | Git | Chunking | Dense | Sparse | Mode | Rerank | k | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@k | p50 (ms) | p95 (ms) |
|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_dense_bge_small_400_50 | `3c54ee92` | `unknown` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | - | dense | no | 5 | 0.644 | 0.711 | 0.733 | - | 0.680 | 0.685 | 7106.0 | 55004.3 |
| agent_hybrid_bge_small_400_50 | `4fc54f37` | `acf52e5` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | no | 5 | 0.756 | 0.867 | 0.889 | - | 0.813 | 0.824 | 11481.0 | 62397.2 |

## Answer Quality, Citations, Abstention & Cost

| Experiment | Run ID | Git | Mode | Faithfulness (95% CI) | Cit. Prec (95% CI) | Cit. Cov (95% CI) | Correctness (95% CI) | Unans. Abstain | False Abstain | p95 (ms) | $/query |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_dense_bge_small_400_50 | `3c54ee92` | `unknown` | full_pipeline | 0.859 [0.750, 0.964] | 0.778 [0.618, 0.889] | 0.679 [0.522, 0.849] | 1.000 [1.000, 1.000] | 1.000 | 0.644 | 55004.3 | $0.0386 |
| agent_hybrid_bge_small_400_50 | `4fc54f37` | `acf52e5` | full_pipeline | 0.886 [0.812, 0.955] | 0.879 [0.787, 0.954] | 0.678 [0.564, 0.774] | 1.000 [1.000, 1.000] | 1.000 | 0.267 | 62397.2 | $0.0424 |

> Notes: Real 55-question `pg16-docs` (37 HTML pages, 163 indexed chunks) evaluation run on AWS EC2 (`m7i-flex.large`) using `nvidia/nemotron-3.5-lightning-30b-a3b` (NVIDIA NIM generator, `enable_thinking=False`) and `gemini-3.5-flash-lite` (Google Gemini separate judge family) with `generate-v3`. `nDCG@k` reports `nDCG@5` (matches `k_values: [1, 3, 5]`). `$/query` reflects conservative unknown-model fallback pricing (`$5/$20` per 1M tokens) for NVIDIA NIM calls. `agent_hybrid_bge_small_400_50` (`4fc54f37`, `acf52e5`, `entailment_check=True`) pushed `faithfulness` **`0.797 → 0.863 → 0.886`**, `correctness` **`1.000` (`33/33`)**, and `false_abstain` **`0.444 → 0.311 → 0.267`** (`3/55` transient `ReadTimeout`s on `pg16-10/23/45` scored `0.0` in `R@5`/`p95`; prior `cedfc4ee` `0`-timeout retrieval was `R@5=0.956`, `MRR=0.902`, `nDCG@5=0.907`). `agent_dense_bge_small_400_50` (`3c54ee92`, baseline) included `8/55` Gemini `429` timeouts at the 55s cap. `agent_hybrid_strict_abstain_400_50` and `agent_hybrid_bge_small_rerank_400_50` are pending next run.
