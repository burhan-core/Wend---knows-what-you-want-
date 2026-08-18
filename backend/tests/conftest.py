"""Shared test fixtures.

Wend's tests run against a real Postgres database rather than SQLite; see
docs/DECISIONS.md ADR-0012 for why, and for the cost that buys.
"""

import os
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

import app.models  # noqa: F401  - registers every table on Base.metadata
from app.db.base import Base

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


# Fixtures whose async work happens on the session-scoped loop. Any test that
# requests one of these (directly or transitively) must itself run on that same
# loop, or it hits the mismatch this hook works around (see the hook's docstring).
# Extend this set if a later task adds another session-scoped async DB fixture.
_SESSION_LOOP_FIXTURES = {"db_engine", "db_connection"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Force DB-touching async tests onto `db_engine`'s session-scoped event loop.

    Why this exists: `asyncio_default_fixture_loop_scope = session` (pytest.ini)
    only sets the loop scope for async *fixtures*; in pytest-asyncio 0.25 there is
    no matching ini option for *tests*, so `asyncio_mode = auto` still tags every
    test with its own function-scoped loop by default. `db_engine`/`db_connection`
    open their asyncpg connection and transaction on the fixture's session-scoped
    loop; a test running on a different (function-scoped) loop that then awaits
    that connection gets asyncpg's "Task ... got Future ... attached to a
    different loop" RuntimeError. Re-tagging the test's own "asyncio" marker with
    `loop_scope="session"` puts the test on the same loop as the fixture.

    What the guard deliberately excludes:
    - Tests that don't use `db_engine`/`db_connection` (checked via
      `item.fixturenames`, which includes fixtures pulled in transitively) are
      left on pytest-asyncio's normal per-test function-scoped loop. Forcing
      *every* async test onto one shared loop would silently remove pytest-
      asyncio's per-test isolation for tests that have nothing to do with this
      problem.
    - A test that already sets its own explicit `loop_scope`/`scope` on its
      `@pytest.mark.asyncio(...)` is left alone rather than overwritten, so a
      deliberate future override isn't silently clobbered by this hook.
    """
    for item in items:
        marker = item.get_closest_marker("asyncio")
        if marker is None:
            continue
        if marker.kwargs.get("loop_scope") or marker.kwargs.get("scope"):
            continue  # test already chose its own loop scope explicitly
        if _SESSION_LOOP_FIXTURES.isdisjoint(item.fixturenames):
            continue  # doesn't touch the session-scoped DB fixtures
        item.add_marker(pytest.mark.asyncio(loop_scope="session"), append=False)


@pytest_asyncio.fixture(scope="session")
async def _schema(db_engine):
    """Create the schema once per session from the model metadata.

    Migrations get their own dedicated test in tests/test_migrations.py rather
    than being the mechanism every other test depends on.
    """
    async with db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield


@pytest_asyncio.fixture
async def db_session(db_engine, _schema) -> AsyncGenerator[AsyncSession, None]:
    """A session inside a transaction that is always rolled back.

    Two tests intentionally trigger an IntegrityError, which aborts the
    DBAPI transaction before this fixture's own rollback runs; the resulting
    "transaction already deassociated from connection" SAWarning is benign
    -- the rollback still executes on the connection that owns it, and there
    is no cross-test leakage.
    """
    async with db_engine.connect() as conn:
        transaction = await conn.begin()
        maker = async_sessionmaker(bind=conn, expire_on_commit=False)
        async with maker() as session:
            yield session
        await transaction.rollback()
