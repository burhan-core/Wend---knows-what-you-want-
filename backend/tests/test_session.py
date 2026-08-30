"""The session dependency commits on success and rolls back on failure."""

import uuid

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.engine import make_url

from app.db.session import get_engine, get_session
from app.models import User
from tests.conftest import TEST_DATABASE_URL


async def test_get_session_yields_a_usable_session():
    agen = get_session()
    session = await agen.__anext__()
    assert await session.scalar(text("SELECT 1")) == 1
    with pytest.raises(StopAsyncIteration):
        await agen.__anext__()


async def test_get_session_rolls_back_when_the_caller_raises():
    """A caller-raised exception must leave no trace of uncommitted work.

    Asserting only `session.in_transaction()` here is not a real test: closing an
    AsyncSession ends any pending transaction as a side effect of closing, so an
    implementation with no try/except and no explicit rollback() would satisfy
    that assertion too. Proving the rollback branch actually ran requires an
    observable side effect -- a row that must be gone afterwards, checked through
    a separate session so we are not just reading the same session's local state.
    """
    user_id = uuid.uuid4()
    agen = get_session()
    session = await agen.__anext__()
    session.add(User(user_id=user_id))
    await session.flush()
    with pytest.raises(RuntimeError):
        await agen.athrow(RuntimeError("handler blew up"))

    verify_agen = get_session()
    verify_session = await verify_agen.__anext__()
    row = await verify_session.scalar(select(User).where(User.user_id == user_id))
    assert row is None
    with pytest.raises(StopAsyncIteration):
        await verify_agen.__anext__()


async def test_get_session_commits_when_the_caller_succeeds():
    """The success branch (`await session.commit()`) has real coverage.

    `identity_client` overrides `get_session` for every other test in the suite,
    so that branch never runs under test - deleting the commit call would leave
    the rest of the suite green. This test calls the real, un-overridden
    `get_session()` end to end and proves the row survives the generator
    completing normally, checked through a *separate* session/connection so we
    are not just reading the first session's local, uncommitted state back.

    The row is a real commit outside the rolled-back `db_session` fixture, so it
    is deleted in a `finally` rather than relying on any fixture's rollback.
    """
    user_id = uuid.uuid4()
    agen = get_session()
    session = await agen.__anext__()
    session.add(User(user_id=user_id))
    with pytest.raises(StopAsyncIteration):
        await agen.__anext__()

    try:
        verify_agen = get_session()
        verify_session = await verify_agen.__anext__()
        row = await verify_session.scalar(select(User).where(User.user_id == user_id))
        assert row is not None
        with pytest.raises(StopAsyncIteration):
            await verify_agen.__anext__()
    finally:
        cleanup_agen = get_session()
        cleanup_session = await cleanup_agen.__anext__()
        await cleanup_session.execute(delete(User).where(User.user_id == user_id))
        with pytest.raises(StopAsyncIteration):
            await cleanup_agen.__anext__()


def test_get_engine_is_bound_to_the_test_database():
    """Guards a safety property nothing else in the suite checks.

    Nothing here fails loudly if this stops being true: a future module-level (or
    fixture-level) call to get_engine() happening before the autouse
    _use_the_test_database fixture points DATABASE_URL at wend_test would
    silently bind the lazy engine to the *development* database instead, and the
    rest of the suite would stay green while quietly reading and writing real dev
    data.
    """
    assert get_engine().url == make_url(TEST_DATABASE_URL)
