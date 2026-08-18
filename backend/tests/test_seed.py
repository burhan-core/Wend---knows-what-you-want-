"""The seeded user is a development fixture and must not reach production."""

import uuid

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.seed import ensure_seeded_user
from app.db.session import get_engine
from app.main import app
from app.models import User


async def test_it_creates_the_seeded_user(db_session):
    await ensure_seeded_user(db_session)
    seeded = await db_session.get(User, uuid.UUID(get_settings().wend_seeded_user_id))
    assert seeded is not None


async def test_it_is_idempotent(db_session):
    await ensure_seeded_user(db_session)
    await ensure_seeded_user(db_session)
    count = await db_session.scalar(
        select(func.count())
        .select_from(User)
        .where(User.user_id == uuid.UUID(get_settings().wend_seeded_user_id))
    )
    assert count == 1


async def test_startup_does_not_seed_outside_development(db_session, monkeypatch):
    # A data migration would put this row in production permanently; a dev-gated
    # startup hook is why it does not.
    from app import main

    monkeypatch.setattr(get_settings(), "wend_env", "production", raising=False)
    await main.seed_if_development(db_session)
    seeded = await db_session.get(User, uuid.UUID(get_settings().wend_seeded_user_id))
    assert seeded is None


async def test_the_app_lifespan_actually_seeds_the_user(monkeypatch):
    """Proves the wiring, not just the functions.

    test_it_creates_the_seeded_user and test_startup_does_not_seed_outside_development
    call ensure_seeded_user / seed_if_development directly -- neither one exercises the
    `lifespan` function on FastAPI(...) itself. Using TestClient as a context manager
    is what makes Starlette actually run the lifespan startup/shutdown handlers (the
    same mechanism the bare, non-context-manager construction in test_health.py proves
    does NOT run).

    The lifespan commits for real against the live engine -- not inside db_session's
    rolled-back transaction -- so the row is deleted afterwards to avoid leaking into
    other tests in this session.
    """
    monkeypatch.setattr(get_settings(), "wend_env", "development", raising=False)
    user_id = uuid.UUID(get_settings().wend_seeded_user_id)
    try:
        with TestClient(app):
            pass  # entering/exiting runs the lifespan's startup and shutdown halves
        async with AsyncSession(get_engine()) as session:
            seeded = await session.get(User, user_id)
            assert seeded is not None
    finally:
        async with AsyncSession(get_engine()) as session:
            seeded = await session.get(User, user_id)
            if seeded is not None:
                await session.delete(seeded)
                await session.commit()
