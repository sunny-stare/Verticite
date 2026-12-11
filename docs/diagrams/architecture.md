# System & LangGraph Agent Architecture

```mermaid
flowchart LR
    Client["Client / Eval Harness"] -->|HTTP /api/v1| FastAPI["FastAPI + Demo Guard"]
    FastAPI -->|/ingest| Ingest["Ingestion + Indexing Service"]
    FastAPI -->|/retrieve| Ret["Retriever (Dense / Hybrid RRF / Reranker)"]
    FastAPI -->|/query| Agent["LangGraph Stateful Agent"]
    FastAPI -->|/approvals| Approval["ApprovalService (resume interrupt)"]
    FastAPI -->|/evals/runs| Eval["EvalService + EvalRunner"]

    Ingest --> PG[("PostgreSQL 16")]
    Ingest --> Qdrant[("Qdrant (dense + sparse)")]
    Ret --> Qdrant
    Agent --> Ret
    Agent --> LLM["LLMClient (Anthropic / OpenAI-compat / FakeLLM)"]
    Agent --> Tools["Bounded Tools (calculator, doc_lookup, create_ticket)"]
    Agent --> PG
    Agent -.->|optional| Langfuse["Langfuse Tracer"]
```

## LangGraph Agent Control Flow

```mermaid
flowchart TD
    Start(["query"]) --> Classify["classify"]
    Classify -->|out_of_scope / chitchat| Abstain["abstain"]
    Classify -->|ambiguous| AskFollowup["ask_followup"]
    Classify -->|calculation / lookup| Tools["tools"]
    Tools -->|consequential=true| ApprovalGate["approval_gate (interrupt)"]
    ApprovalGate -->|approved| ExecTool["execute_tool"]
    ApprovalGate -->|rejected| Abstain
    Tools -->|read-only| ExecTool
    ExecTool --> Generate["generate"]
    Classify -->|factual| Retrieve["retrieve"]
    Retrieve --> Grade["grade_evidence"]
    Grade -->|sufficient| Generate
    Grade -->|insufficient & attempt < 2| Rewrite["rewrite_query"]
    Rewrite --> Retrieve
    Grade -->|insufficient & attempt >= 2| Abstain
    Generate --> Validate["validate_citations"]
    Validate -->|valid| Finalize["finalize"]
    Validate -->|invalid & regen < 1| Generate
    Validate -->|invalid & regen >= 1| Abstain
    Abstain --> Finalize
    AskFollowup --> Finalize
```
