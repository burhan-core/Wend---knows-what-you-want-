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
from app.config import get_settings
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


@pytest.fixture(autouse=True, scope="session")
def _use_the_test_database():
    """Every test runs against wend_test, never the development database."""
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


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
    """Put every async test on one shared, session-scoped event loop by default.

    Why this exists: `asyncio_default_fixture_loop_scope = session` (pytest.ini)
    only sets the loop scope for async *fixtures*; in pytest-asyncio 0.25 there is
    no matching ini option for *tests*, so `asyncio_mode = auto` still tags every
    test with its own function-scoped loop by default. That mismatch is not
    survivable: pytest-asyncio 0.25 does not reliably support mixing a
    session-scoped async fixture (like `db_engine`) with function-scoped async
    tests, because the session-scoped loop is lazily created on first use. If a
    plain function-scoped async test runs — and is torn down — before anything
    requests `db_engine`, the session loop that gets bound afterwards no longer
    lines up with the one later tests run on, and every later test that touches
    `db_engine`/`db_connection`/`db_session` fails with asyncpg's "Task ... got
    Future ... attached to a different loop" RuntimeError. Critically, this is
    order-dependent: it does not reproduce if a `db_engine`-based test happens to
    run first, only under whatever collection order pytest picks (alphabetical,
    by default) — which makes it look like it points at unrelated code.

    History: this hook originally retagged only tests that used
    `db_engine`/`db_connection` (checked via `item.fixturenames`), leaving every
    other async test on pytest-asyncio's normal per-test function-scoped loop, on
    the theory that forcing everything onto one shared loop was an unnecessary
    loss of per-test isolation. That guard was removed after Task 4 added the
    first async test outside it (`test_migrations_match_the_models`, which uses
    only a function-scoped fixture with no engine of its own) and immediately hit
    the failure above merely by running before `db_engine` was first
    instantiated. The earlier objection was theoretical; this failure was
    concrete and order-dependent, which is the most expensive kind to debug — it
    passes locally, fails in CI, and blames innocent code. If you are tempted to
    narrow this hook again, put it back to a `db_engine`-only guard, know that it
    was tried once and reverted for exactly this reason, and prove first that no
    other test can ever run, and be torn down, before `db_engine`'s first use.

    The cost accepted in exchange: async tests share one event loop, so a test
    that leaves a dangling task could in principle affect the next one. That risk
    is real but small and detectable, and it is far cheaper than an
    order-dependent failure in an unrelated file.

    The escape hatch: a test that already sets its own explicit `loop_scope`/
    `scope` on its `@pytest.mark.asyncio(...)` is left alone rather than
    overwritten, so a future test that genuinely needs loop isolation from the
    rest of the suite can opt out deliberately.
    """
    for item in items:
        marker = item.get_closest_marker("asyncio")
        if marker is None:
            continue
        if marker.kwargs.get("loop_scope") or marker.kwargs.get("scope"):
            continue  # test already chose its own loop scope explicitly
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
async def migration_database():
    """A database owned solely by the migration tests, empty at every entry.

    Dropping and recreating rather than downgrading: a broken downgrade is one of
    the things these tests exist to catch, so setup must not depend on it.
    """
    name = "wend_migrations_test"
    engine = create_async_engine(_ADMIN_URL, isolation_level="AUTOCOMMIT")
    async with engine.connect() as conn:
        await conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        await conn.execute(text(f'CREATE DATABASE "{name}"'))
    await engine.dispose()
    yield


@pytest_asyncio.fixture
async def identity_client(db_session):
    """A throwaway app exposing one route behind get_current_user.

    1A owns no HTTP surface of its own - POST /events arrives in slice 1B - so the
    dependency is exercised through a probe route rather than by inventing an
    endpoint that docs/API_SPEC.md does not describe.
    """
    import uuid as _uuid
    from typing import Annotated

    from fastapi import Depends, FastAPI
    from httpx import ASGITransport, AsyncClient

    from app.api.deps import get_current_user
    from app.db.session import get_session

    probe_app = FastAPI()

    @probe_app.get("/probe")
    async def probe(user_id: Annotated[_uuid.UUID, Depends(get_current_user)]) -> dict:
        return {"user_id": str(user_id)}

    async def _override_session():
        yield db_session

    probe_app.dependency_overrides[get_session] = _override_session
    transport = ASGITransport(app=probe_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest_asyncio.fixture
async def client(db_session):
    """The real app, with only the database session swapped for the rolled-back one.

    Deliberately not a second throwaway app like `identity_client`: from slice 1B
    onward there is a real HTTP surface, and the routers, exception handlers and
    prefixes are part of what these tests exist to cover.
    """
    from httpx import ASGITransport, AsyncClient

    from app.db.session import get_session
    from app.main import app

    async def _override_session():
        yield db_session

    app.dependency_overrides[get_session] = _override_session
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client
    app.dependency_overrides.clear()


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
