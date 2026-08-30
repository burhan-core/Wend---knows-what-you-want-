"""Development-only provisioning of the seeded user (ADR-0003).

Deliberately not an Alembic data migration: that would place a development
fixture permanently into the production database.
"""

import uuid

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models import User


async def ensure_seeded_user(session: AsyncSession) -> None:
    """Idempotent: safe to call on every boot."""
    user_id = uuid.UUID(get_settings().wend_seeded_user_id)
    await session.execute(
        insert(User).values(user_id=user_id).on_conflict_do_nothing(index_elements=["user_id"])
    )
    await session.flush()
