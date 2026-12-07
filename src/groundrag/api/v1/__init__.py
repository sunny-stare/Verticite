"""Version 1 API router assembly."""

from __future__ import annotations

from fastapi import APIRouter

from groundrag.api.v1.health import router as health_router

v1_router = APIRouter()
v1_router.include_router(health_router)
