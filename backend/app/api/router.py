"""The versioned API surface. Every endpoint lives under /api/v1."""

from fastapi import APIRouter

from app.api.routes import events, items

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(events.router)
api_router.include_router(items.router)
