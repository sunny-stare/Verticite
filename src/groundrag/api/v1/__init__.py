"""Version 1 API router assembly."""

from fastapi import APIRouter

from groundrag.api.v1.approvals import router as approvals_router
from groundrag.api.v1.chunks import router as chunks_router
from groundrag.api.v1.documents import router as documents_router
from groundrag.api.v1.evals import router as evals_router
from groundrag.api.v1.health import router as health_router
from groundrag.api.v1.ingest import router as ingest_router
from groundrag.api.v1.query import router as query_router
from groundrag.api.v1.retrieve import router as retrieve_router
from groundrag.api.v1.runs import router as runs_router

v1_router = APIRouter()
v1_router.include_router(health_router)
v1_router.include_router(ingest_router)
v1_router.include_router(documents_router)
v1_router.include_router(chunks_router)
v1_router.include_router(retrieve_router)
v1_router.include_router(query_router)
v1_router.include_router(runs_router)
v1_router.include_router(approvals_router)
v1_router.include_router(evals_router)
