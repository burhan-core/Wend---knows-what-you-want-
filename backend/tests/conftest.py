"""Shared test fixtures.

Wend's tests run against a real Postgres database rather than SQLite; see
docs/DECISIONS.md ADR-0012 for why, and for the cost that buys.
"""

import os

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+asyncpg://wend:wend@localhost:5433/wend_test",
)
_TEST_DB_NAME = TEST_DATABASE_URL.rsplit("/", 1)[1]
_ADMIN_URL = TEST_DATABASE_URL.rsplit("/", 1)[0] + "/postgres"

_UNREACHABLE = f"""
Cannot reach Postgres at {_ADMIN_URL}.

Wend's tests run against real Postgres, not SQLite (docs/DECISIONS.md ADR-0012),
so the datastores must be running before pytest:

    docker compose up -d

Override the target with TEST_DATABASE_URL if you run Postgres elsewhere.
"""


async def _create_test_database_if_missing() -> None:
    engine = create_async_engine(_ADMIN_URL, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": _TEST_DB_NAME},
            )
            if not exists:
                await conn.execute(text(f'CREATE DATABASE "{_TEST_DB_NAME}"'))
    except OSError:
        # Raw asyncpg connection errors are OSError subclasses. Surfacing the raw
        # error here sends people debugging their driver instead of starting Docker.
        pytest.exit(_UNREACHABLE, returncode=1)
    finally:
        await engine.dispose()


@pytest_asyncio.fixture(scope="session")
async def db_engine():
    await _create_test_database_if_missing()
    # NullPool: connections aren't cached across checkouts, so a connection opened
    # under one event loop is never handed back out under another. Belt-and-braces
    # alongside the pytest_collection_modifyitems hook below, which is the fix for
    # the actual mismatch (see its docstring).
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_connection(db_engine):
    """A connection inside a transaction that is always rolled back.

    Tests therefore never see each other's rows and never need cleanup code.
    """
    async with db_engine.connect() as conn:
        transaction = await conn.begin()
        yield conn
        await transaction.rollback()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run every async test on the same session-scoped event loop as `db_engine`.

    `asyncio_default_fixture_loop_scope = session` (pytest.ini) only sets the loop
    scope for async *fixtures*; in pytest-asyncio 0.25 there is no matching ini
    option for tests, so `asyncio_mode = auto` still tags each test with a
    function-scoped loop. A test then awaits a connection whose transaction was
    opened on the fixture's session-scoped loop, which asyncpg rejects with
    "Task ... got Future ... attached to a different loop". Re-tagging every
    already-collected "asyncio" item with `loop_scope="session"` here keeps that
    fix in one place instead of requiring a marker on every test module.
    """
    for item in items:
        if item.get_closest_marker("asyncio") is not None:
            item.add_marker(pytest.mark.asyncio(loop_scope="session"), append=False)
