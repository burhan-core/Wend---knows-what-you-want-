"""The session dependency commits on success and rolls back on failure."""

import pytest
from sqlalchemy import text

from app.db.session import get_session


async def test_get_session_yields_a_usable_session():
    agen = get_session()
    session = await agen.__anext__()
    assert await session.scalar(text("SELECT 1")) == 1
    with pytest.raises(StopAsyncIteration):
        await agen.__anext__()


async def test_get_session_rolls_back_when_the_caller_raises():
    agen = get_session()
    session = await agen.__anext__()
    await session.execute(text("CREATE TEMP TABLE probe (n int)"))
    with pytest.raises(RuntimeError):
        await agen.athrow(RuntimeError("handler blew up"))
    assert not session.in_transaction()
