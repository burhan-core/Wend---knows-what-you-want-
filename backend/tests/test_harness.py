"""The test harness reaches a real Postgres, not a substitute (ADR-0012)."""

from sqlalchemy import text


async def test_test_database_is_reachable(db_connection):
    assert await db_connection.scalar(text("SELECT 1")) == 1


async def test_test_database_is_really_postgres(db_connection):
    # ADR-0012: the schema depends on jsonb, uuid and CHECK constraints. A harness
    # that silently fell back to SQLite would test almost none of this slice.
    version = await db_connection.scalar(text("SELECT version()"))
    assert "PostgreSQL" in version
