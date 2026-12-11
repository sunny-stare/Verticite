# Ingestion & Indexing Pipeline

```mermaid
flowchart LR
    Raw["corpora/<name>/raw/*.{html,pdf,md}"] --> Discover["discover (manifest + SHA-256)"]
    Discover --> Parse["parse (bs4/trafilatura, pymupdf, markdown-it-py)"]
    Parse --> Clean["clean + normalize + extract metadata"]
    Clean --> Chunk["chunk (heading_aware / recursive, char offsets)"]
    Chunk --> Dedupe["dedupe (exact SHA-256 + MinHash near-dup)"]
    Dedupe --> PG[("PostgreSQL: documents, chunks, ingestion_jobs")]
    PG --> Embed["embed (dense bge-small + sparse bm25)"]
    Embed --> Qdrant[("Qdrant: chunks__<cfg>__<dense>__<sparse>")]
```

- **Idempotency:** unchanged `content_hash` skips re-parsing; `Qdrant` point IDs equal `chunks.id`.
- **Reproducibility:** `PostgreSQL` is the source of truth; `groundrag ingest --rebuild` rebuilds Qdrant collections deterministically from `chunks`.
