# Evaluation Dataset: `pg16-docs` v1.0.0

- **Dataset name:** `pg16-docs`
- **Version:** `1.0.0` (frozen prior to any retrieval tuning)
- **Date authored:** `2026-12-07`
- **Corpus:** 37 official PostgreSQL 16 HTML documentation pages (PostgreSQL License) covering indexes, query planning, MVCC/locking, routine vacuuming/reindexing, and replication (`corpora/pg16-docs/manifest.json`).
- **Content hash (SHA-256 of `questions.jsonl`):** `6dd263079257bea9cbb0b474e935d3be1db17dfbe4db8c54fc0b6d6624bc7667`

## Composition
- **Total questions:** 55
- **Answerable:** 45 (81.8%) across 5 categories (`indexes`, `query_planning`, `mvcc_locking`, `maintenance`, `replication`) and 3 difficulty levels (`easy`, `medium`, `hard`)
- **Unanswerable:** 10 (18.2%) covering out-of-scope databases/tools and PostgreSQL subsystems outside this 37-page subset

## Authoring Protocol
1. Questions and reference answers were authored from the parsed normalized text of the 37 PostgreSQL 16 HTML pages before running any retrieval baseline or tuning experiments.
2. Gold evidence is stored as document-level character spans (`doc_source_uri`, `char_start`, `char_end`, `quote`) verified programmatically (`doc_text[char_start:char_end] == quote`) so gold labels remain invariant across chunking experiments.
3. Unanswerable questions have `answerable: false` and `gold_evidence: []`.
4. This `1.0.0` dataset is frozen; any future edits must bump the version (`1.1.0` / `2.0.0`).
