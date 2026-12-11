# Deployment Architecture

```mermaid
flowchart LR
    User["Internet Client"] -->|HTTPS 443 (auto-TLS)| Caddy["Caddy Reverse Proxy"]
    Caddy -->|HTTP :8000| API["GroundRAG FastAPI Container"]
    API -->|asyncpg :5432| DB[("PostgreSQL 16")]
    API -->|HTTP :6333| Qdrant[("Qdrant")]
    API -.->|optional| Langfuse["Langfuse"]

    subgraph CI/CD ["GitHub Actions"]
        PR["PR -> quality + integration + security + docker"]
        Tag["git tag v*.*.* -> GHCR image"]
        Deploy["manual Deploy demo -> SSH + docker compose pull/up + alembic upgrade head"]
    end
```
