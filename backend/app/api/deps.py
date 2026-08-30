"""The only place in the system where a user identity is resolved.

ADR-0003 makes this load-bearing: every service function below takes `user_id` as
an explicit parameter, every behavioural table carries it as a real foreign key,
and no module-level current-user global exists. tests/test_discipline.py enforces
that rather than trusting it. Adding OAuth later rewrites this function and
nothing beneath it.
"""

import uuid
from typing import Annotated

from fastapi import Depends, Request, Response
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_session
from app.models import User

COOKIE_NAME = "wend_uid"
COOKIE_MAX_AGE = 60 * 60 * 24 * 365  # one year


def _parse(raw: str | None) -> uuid.UUID | None:
    if not raw:
        return None
    try:
        return uuid.UUID(raw)
    except ValueError:
        # A malformed cookie is a stale or hand-edited one, not an attack. Mint
        # a fresh identity rather than failing a request the user cannot fix.
        return None


async def get_current_user(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> uuid.UUID:
    settings = get_settings()
    user_id = _parse(request.cookies.get(COOKIE_NAME))

    if user_id is None:
        if settings.wend_env == "development":
            # ADR-0003: fall back to the seeded dev user so local work has a
            # stable identity across browsers and restarts.
            user_id = uuid.UUID(settings.wend_seeded_user_id)
        else:
            user_id = uuid.uuid4()
        response.set_cookie(
            COOKIE_NAME,
            str(user_id),
            httponly=True,
            samesite="lax",
            max_age=COOKIE_MAX_AGE,
            path="/",
            # Not secure in development: local dev runs over plain HTTP on
            # localhost, so hardcoding secure=True would silently break the
            # cookie there. Everywhere else, secure is warranted even though
            # this is only an anonymous per-device id in v1 - it stops being
            # anonymous once the OAuth migration ADR-0003 anticipates lands,
            # and setting the default now is cheaper than remembering it then.
            secure=settings.wend_env != "development",
        )

    # get-then-add is not safe here: two concurrent first requests carrying the
    # same fresh cookie can both miss the session.get() before either commits,
    # and the second insert then raises IntegrityError. Use the same upsert
    # idiom as app/db/seed.py instead of "simplifying" this back to get-then-add.
    await session.execute(
        insert(User).values(user_id=user_id).on_conflict_do_nothing(index_elements=["user_id"])
    )
    await session.flush()

    return user_id
