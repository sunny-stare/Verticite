| Experiment | Run ID | Git | Chunking | Dense | Sparse | Mode | Rerank | k | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@10 | p50 (ms) | p95 (ms) |
|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_bge_small_200_50 | `fa96eaee` | `4ead94d` | heading_aware(200/50) | BAAI/bge-small-en-v1.5 | - | dense | no | 10 | 0.733 | 0.889 | 0.978 | 0.978 | 0.826 | 0.997 | 25.0 | 33.6 |
| dense_bge_small_400_100 | `c3727880` | `4ead94d` | heading_aware(400/100) | BAAI/bge-small-en-v1.5 | - | dense | no | 10 | 0.867 | 0.911 | 0.911 | 0.978 | 0.891 | 0.981 | 32.0 | 45.0 |
| dense_bge_small_400_50 | `0cbaba07` | `4ead94d` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | - | dense | no | 10 | 0.778 | 0.889 | 0.911 | 0.978 | 0.844 | 0.907 | 28.0 | 44.4 |
| dense_bge_small_800_50 | `453e6291` | `4ead94d` | heading_aware(800/50) | BAAI/bge-small-en-v1.5 | - | dense | no | 10 | 0.800 | 0.933 | 0.956 | 0.978 | 0.867 | 0.886 | 24.0 | 32.7 |
| dense_bge_small_rerank_400_50 | `4e298f90` | `4ead94d` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | - | dense | yes | 10 | 0.911 | 0.956 | 0.978 | 0.978 | 0.938 | 0.981 | 6145.0 | 8159.2 |
| dense_minilm_400_50 | `d0597e7a` | `4ead94d` | heading_aware(400/50) | sentence-transformers/all-MiniLM-L6-v2 | - | dense | no | 10 | 0.667 | 0.889 | 0.956 | 0.956 | 0.777 | 0.840 | 22.0 | 24.3 |
| hybrid_bge_small_bm25_400_50 | `f691b86f` | `4ead94d` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | no | 10 | 0.844 | 0.956 | 0.978 | 1.000 | 0.904 | 0.961 | 32.0 | 38.0 |
| hybrid_bge_small_bm25_k5_400_50 | `0234da7b` | `4ead94d` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | no | 5 | 0.844 | 0.956 | 0.978 | - | 0.902 | - | 23.0 | 28.3 |
| hybrid_bge_small_bm25_rerank_400_50 | `3e786c72` | `4ead94d` | heading_aware(400/50) | BAAI/bge-small-en-v1.5 | Qdrant/bm25 | hybrid | yes | 10 | 0.933 | 0.978 | 1.000 | 1.000 | 0.961 | 1.004 | 7581.0 | 8256.6 |
