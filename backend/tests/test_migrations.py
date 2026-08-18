"""Migrations are the artifact production runs; the models are only their source.

These two tests are the whole reason migrations are not also the mechanism the
rest of the suite uses to build its schema.
"""

import os
import subprocess
import sys
from pathlib import Path

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy.ext.asyncio import create_async_engine

import app.models  # noqa: F401  - registers every table on Base.metadata
from app.db.base import Base
from tests.conftest import TEST_DATABASE_URL

BACKEND = Path(__file__).resolve().parents[1]

# Migrations get their OWN database. The rest of the suite builds its schema from
# Base.metadata (tests/conftest.py::_schema); running alembic against that same
# database would hit tables that already exist with no alembic_version row to
# explain them. Two mechanisms, two databases, neither deferring to the other.
MIGRATION_DATABASE_URL = TEST_DATABASE_URL.rsplit("/", 1)[0] + "/wend_migrations_test"


def _alembic(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        env={**os.environ, "DATABASE_URL": MIGRATION_DATABASE_URL},
    )


def test_migrations_round_trip(migration_database):
    # Down to nothing and back up again. A downgrade that does not work is a
    # migration you cannot back out of in production.
    up = _alembic("upgrade", "head")
    assert up.returncode == 0, up.stderr
    down = _alembic("downgrade", "base")
    assert down.returncode == 0, down.stderr
    again = _alembic("upgrade", "head")
    assert again.returncode == 0, again.stderr


async def test_migrations_match_the_models(migration_database):
    # The failure mode this catches: someone adds a column to a model and forgets
    # to generate the migration. Everything passes locally, production has no column.
    up = _alembic("upgrade", "head")
    assert up.returncode == 0, up.stderr
    engine = create_async_engine(MIGRATION_DATABASE_URL)
    try:
        async with engine.connect() as conn:
            diff = await conn.run_sync(
                lambda sync_conn: compare_metadata(
                    MigrationContext.configure(sync_conn), Base.metadata
                )
            )
    finally:
        await engine.dispose()
    assert diff == [], f"models and migrations have drifted: {diff}"
