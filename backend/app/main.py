"""Wend API entrypoint.

Currently implemented: Phase 1 - items embedded into one shared space, a taste
vector as a weighted combination of rated items, and ANN retrieval. The Phase 0
re-ranker artifact does not exist yet, so ranking is raw cosine and says so in
model_version; see docs/DECISIONS.md for the phase log.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.router import api_router
from app.config import get_settings
from app.db.seed import ensure_seeded_user
from app.db.session import dispose_engine, get_engine
from app.ingestion.seed_catalog import ingest_seed_catalog

# Bumped as each phase lands, and asserted by tests, so the running service can
# never be ambiguous about which algorithm phase it implements (spec Section 6).
CURRENT_PHASE = 2


async def seed_if_development(session: AsyncSession) -> None:
    """Extracted so the environment gate itself is testable."""
    if get_settings().wend_env == "development":
        await ensure_seeded_user(session)
        # The bundled catalog, so a clean checkout has something to recommend
        # from without any API keys. Idempotent, hence safe at every boot.
        await ingest_seed_catalog(session)


@asynccontextmanager
async def lifespan(app: FastAPI):
    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        await seed_if_development(session)
        await session.commit()
    yield
    await dispose_engine()


app = FastAPI(
    title="Wend API",
    description="Cross-domain, mood-aware personal taste dashboard.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,  # required for the per-device identity cookie
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(api_router)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "phase": CURRENT_PHASE,
        "env": get_settings().wend_env,
    }
