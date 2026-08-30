"""The versioned API surface. Every endpoint lives under /api/v1."""

from fastapi import APIRouter

from app.api.routes import dashboard, events, items, recommendations, taste

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(events.router)
api_router.include_router(items.router)
api_router.include_router(recommendations.router)
api_router.include_router(taste.router)
api_router.include_router(dashboard.router)
