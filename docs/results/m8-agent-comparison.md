| Experiment | Run ID | Git | Chunking | Dense | Sparse | Mode | Rerank | k | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@10 | p50 (ms) | p95 (ms) |
|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_dense_bge_small_400_50 | `827aa608` | `5602550` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | - | dense | no | 5 | 0.000 | 0.000 | 0.000 | - | 0.000 | - | 27.0 | 31.6 |
| agent_hybrid_bge_small_400_50 | `94ce8ca1` | `5602550` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | no | 5 | 0.044 | 0.200 | 0.333 | - | 0.140 | - | 31.0 | 35.0 |
| agent_hybrid_bge_small_rerank_400_50 | `7dd92119` | `5602550` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | yes | 5 | 0.711 | 0.844 | 0.867 | - | 0.780 | - | 29.0 | 35.0 |
| agent_hybrid_strict_abstain_400_50 | `c1ee2b09` | `5602550` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | no | 5 | 0.044 | 0.200 | 0.333 | - | 0.140 | - | 26.0 | 35.3 |

## Answer Quality, Citations, Abstention & Cost

| Experiment | Run ID | Git | Mode | Faithfulness (95% CI) | Cit. Prec (95% CI) | Cit. Cov (95% CI) | Correctness (95% CI) | Unans. Abstain | False Abstain | p95 (ms) | $/query |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agent_dense_bge_small_400_50 | `827aa608` | `5602550` | full_pipeline | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 | 0.000 | 31.6 | $0.0000 |
| agent_hybrid_bge_small_400_50 | `94ce8ca1` | `5602550` | full_pipeline | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 | 0.000 | 35.0 | $0.0000 |
| agent_hybrid_bge_small_rerank_400_50 | `7dd92119` | `5602550` | full_pipeline | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 | 0.000 | 35.0 | $0.0000 |
| agent_hybrid_strict_abstain_400_50 | `c1ee2b09` | `5602550` | full_pipeline | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.200 | 0.000 | 35.3 | $0.0000 |
