"""The seeded user is a development fixture and must not reach production."""

import uuid

from sqlalchemy import func, select

from app.config import get_settings
from app.db.seed import ensure_seeded_user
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
