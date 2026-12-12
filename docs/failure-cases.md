# Failure Cases & Root-Cause Analysis

Hybrid retrieval recovered evidence that dense search missed for queries containing `ANALYZE` and `ORDER BY`. One question about Serializable isolation still missed at five results. The agent runs also exposed a separate failure: the fake model accepted evidence for questions outside the corpus. The table connects each observation to its question and run. [Retrieval results](results/m5-retrieval-comparison.md) · [Agent results](results/m8-agent-comparison.md)

## Root-Cause Taxonomy

| Category | Description |
|---|---|
| `dense_lexical_mismatch` | Dense embeddings miss exact PostgreSQL terms/acronyms (`ANALYZE`, `ORDER BY ... LIMIT n`, `SSI`) within top-k. |
| `cross_section_terminology` | Gold span uses different phrasing than the query (e.g. predicate locks / `SIREAD` vs "without blocking"). |
| `synthetic_embedder_limit` | `FakeEmbedder` (hashing trick) in offline `--fakes` runs lacks semantic similarity, causing misses on paraphrase queries. |
| `out_of_scope_classification_leak` | Out-of-scope or unanswerable PostgreSQL subsystem queries pass `classify` as `factual` and `grade_evidence` when `min_score_threshold=0.0`. |

## Documented Failure Cases (12 cases)

| # | Experiment | Eval Run ID | Agent Run ID | QID | Category | Root-Cause Category | Observation & Mitigation |
|---:|---|---|---|---|---|---|---|
| 1 | `dense_bge_small_400_50` | `0cbaba07` | — | `pg16-18` | `query_planning` | `dense_lexical_mismatch` | "Why can estimated costs and row counts from `ANALYZE` vary slightly..." missed in dense top-5 (`R@5=0.0`). Resolved by Hybrid RRF (`f691b86f`). |
| 2 | `dense_bge_small_400_50` | `0cbaba07` | — | `pg16-23` | `query_planning` | `dense_lexical_mismatch` | "Why is an index useful when combining `ORDER BY` with `LIMIT n`?" missed in dense top-5 (`R@5=0.0`). Resolved by Hybrid RRF (`f691b86f`). |
| 3 | `dense_bge_small_400_50` | `0cbaba07` | — | `pg16-27` | `mvcc_locking` | `dense_lexical_mismatch` | "What is the strictest transaction isolation level supported on hot standby?" missed in dense top-5 (`R@5=0.0`). Resolved by Hybrid RRF (`f691b86f`). |
| 4 | `hybrid_bge_small_bm25_400_50` | `f691b86f` | — | `pg16-25` | `mvcc_locking` | `cross_section_terminology` | "How does PostgreSQL implement Serializable isolation without blocking..." missed in hybrid top-5 (`R@5=0.0`, present in top-10). Resolved by cross-encoder rerank (`3e786c72`). |
| 5 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `6fdcd3ff` | `pg16-13` | `indexes` | `synthetic_embedder_limit` | "How many collations can a single PostgreSQL index column support?" missed in top-5 (`R@5=0.0`) under `FakeEmbedder`. Use `BAAI/bge-small-en-v1.5` in live/local runs. |
| 6 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `e44a7aa4` | `pg16-19` | `query_planning` | `synthetic_embedder_limit` | "Where does PostgreSQL store total entry counts and disk page counts..." (`pg_class`) missed in top-5 (`R@5=0.0`) under `FakeEmbedder`. |
| 7 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `1c630f6f` | `pg16-24` | `mvcc_locking` | `synthetic_embedder_limit` | "Why do reads and writes not block each other under PostgreSQL MVCC?" missed in top-5 (`R@5=0.0`) under `FakeEmbedder`. |
| 8 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `2d8ced81` | `pg16-30` | `mvcc_locking` | `synthetic_embedder_limit` | "Can a single PostgreSQL transaction conflict with its own table locks?" missed in top-5 (`R@5=0.0`) under `FakeEmbedder`. |
| 9 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `4dbadc89` | `pg16-47` | `out_of_scope` | `out_of_scope_classification_leak` | Kafka consumer group rebalance question (`answerable=false`) was not abstained (`abstention_correct=false`). Mitigate with real classifier LLM + non-zero `min_score_threshold`. |
| 10 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `f3204e59` | `pg16-48` | `out_of_scope` | `out_of_scope_classification_leak` | `pgvector` HNSW `ef_construction` question (`answerable=false`, external extension) was not abstained (`abstention_correct=false`). |
| 11 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `c8986899` | `pg16-50` | `out_of_scope` | `out_of_scope_classification_leak` | PL/pgSQL `EXCEPTION` block question (`answerable=false`, outside 37-page subset) was not abstained (`abstention_correct=false`). |
| 12 | `agent_hybrid_bge_small_rerank_400_50` | `7dd92119` | `2c918d0a` | `pg16-51` | `out_of_scope` | `out_of_scope_classification_leak` | `pg_stat_statements.track_utility` question (`answerable=false`, outside subset) was not abstained (`abstention_correct=false`). |

## Known System Limitations

1. **Corpus scope:** 37 PostgreSQL 16 HTML pages (indexes, planner stats, MVCC/locking, vacuum/reindex, replication); valid PostgreSQL questions outside those chapters (e.g. PL/pgSQL, wire protocol, extensions) are out of scope.
2. **English-only & no OCR:** Scanned PDFs and non-English queries are unsupported in v1.
3. **CPU reranker latency:** `BAAI/bge-reranker-base` improves `R@1` (`0.844 -> 0.933` in M5 `3e786c72`) at the cost of `~7.6s` p50 CPU latency (`ADR-0008`), so reranking is opt-in per query.
4. **Judge bias:** Automated faithfulness and correctness scores rely on an LLM judge; `ADR-0002` mitigates self-preference bias by requiring a different model family for the judge than the generator.
