# Slice 1A — Persistence Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the database layer Phase 1 stands on — SQLAlchemy models for the four tables,
Alembic migrations, an async session dependency, and the single `get_current_user()` function that
ADR-0003 makes load-bearing.

**Architecture:** SQLAlchemy 2.0 declarative models (`Mapped` / `mapped_column`) over asyncpg,
with enums stored as VARCHAR + CHECK (ADR-0011) and a `MetaData` naming convention set before the
first migration. Tests run against a real Postgres `wend_test` database (ADR-0012), each in a
transaction that is rolled back. Identity resolves in exactly one function; a source-scan test
enforces that it stays that way.

**Tech Stack:** Python 3.12 · FastAPI 0.115 · SQLAlchemy 2.0.36 (asyncio) · asyncpg 0.30 ·
Alembic 1.14 · pytest 8.3 + pytest-asyncio 0.25 · httpx 0.28 · Postgres 16

**Spec:** `docs/superpowers/specs/2026-08-18-persistence-foundation-design.md`

## Global Constraints

- **Python 3.12 only** — not 3.13/3.14 (ADR-0001). Local venv at `backend/.venv`.
- **Line length 100**, ruff `select = ["E", "F", "I", "UP", "B"]`, black — both must pass.
- **Local Postgres is on port 5433**, not 5432 (ADR-0009). CI uses 5432.
- **`asyncio_mode = auto`** is already set in `backend/pytest.ini` — do not add `@pytest.mark.asyncio`.
- **`CURRENT_PHASE` stays `0`.** 1A is not all of Phase 1 and `tests/test_health.py` asserts the
  value. Do not touch it.
- **Enums are `native_enum=False` with `values_callable`** (ADR-0011). Never a native PG ENUM type.
- **Every behavioural table carries `user_id` as a real foreign key**, never DB-defaulted (ADR-0003).
- All commands below run from `backend/`. On Windows the interpreter is
  `./.venv/Scripts/python.exe`; on macOS/Linux it is `./.venv/bin/python`. Written as `PY` below.

## Spec clarification resolved in this plan

The spec's Identity section says "cookie absent → mint uuid4". ADR-0003 says `get_current_user()`
"reads a `wend_uid` cookie, mints one on first visit, and **falls back to a seeded dev user**."
Those are not the same behaviour, and the seeded user does nothing at all under the spec's wording.

**Resolved in favour of the ADR:** when the cookie is absent, `get_current_user()` falls back to the
seeded user id **in development only**, and mints a fresh uuid4 in every other environment. Both
branches are covered by tests in Task 6. If the reviewer prefers "always mint", change Task 6 Step 3
and delete `test_development_falls_back_to_the_seeded_user`; nothing else depends on it.

---

### Task 1: Test harness against real Postgres

Establishes the fixture layer and the CI service. No application code yet — this task's deliverable
is that `pytest` can reach a real Postgres and says something useful when it cannot.

**Files:**
- Create: `backend/tests/conftest.py`
- Create: `backend/tests/test_harness.py`
- Modify: `.github/workflows/ci.yml`
- Modify: `infra/github-actions/ci.yml` (kept byte-identical to the above)

**Interfaces:**
- Consumes: nothing
- Produces: `TEST_DATABASE_URL: str`, and the pytest fixtures `db_engine` (session-scoped
  `AsyncEngine`) and `db_connection` (function-scoped `AsyncConnection` in a rolled-back transaction)

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_harness.py`:

```python
"""The test harness reaches a real Postgres, not a substitute (ADR-0012)."""

from sqlalchemy import text


async def test_test_database_is_reachable(db_connection):
    assert await db_connection.scalar(text("SELECT 1")) == 1


async def test_test_database_is_really_postgres(db_connection):
    # ADR-0012: the schema depends on jsonb, uuid and CHECK constraints. A harness
    # that silently fell back to SQLite would test almost none of this slice.
    version = await db_connection.scalar(text("SELECT version()"))
    assert "PostgreSQL" in version
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_harness.py -v`
Expected: FAIL — `fixture 'db_connection' not found`

- [ ] **Step 3: Write the fixtures**

Create `backend/tests/conftest.py`:

```python
"""Shared test fixtures.

Wend's tests run against a real Postgres database rather than SQLite; see
docs/DECISIONS.md ADR-0012 for why, and for the cost that buys.
"""

import os

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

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
    engine = create_async_engine(TEST_DATABASE_URL)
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
```

Note: `pytest.ini` already sets `asyncio_default_fixture_loop_scope = function`. A session-scoped
async fixture needs a session-scoped loop, so also update `backend/pytest.ini`:

```ini
[pytest]
testpaths = tests
asyncio_mode = auto
asyncio_default_fixture_loop_scope = session
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `docker compose up -d` (from the repo root), then `PY -m pytest tests/ -v`
Expected: PASS — the two new tests plus the three existing `test_health.py` tests.

Then confirm the failure path is useful: stop Postgres with `docker compose stop postgres`, run
`PY -m pytest tests/test_harness.py`, and check the output names `docker compose up -d`. Restart it
with `docker compose start postgres`.

- [ ] **Step 5: Add the Postgres service to CI**

In `.github/workflows/ci.yml`, inside the `backend` job, add a `services` block after
`working-directory: backend` and before `steps:`, and an `env` on the pytest step:

```yaml
  backend:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: backend
    services:
      postgres:
        image: postgres:16-alpine
        env:
          POSTGRES_USER: wend
          POSTGRES_PASSWORD: wend
          POSTGRES_DB: wend
        ports:
          - 5432:5432
        options: >-
          --health-cmd "pg_isready -U wend -d wend"
          --health-interval 5s
          --health-timeout 5s
          --health-retries 10
    steps:
```

and change the final backend step from `- run: pytest -q` to:

```yaml
      - run: pytest -q
        env:
          # CI Postgres is on the default port; local dev is on 5433 (ADR-0009).
          TEST_DATABASE_URL: postgresql+asyncpg://wend:wend@localhost:5432/wend_test
```

Copy the same file to `infra/github-actions/ci.yml` — the header comment says the two are kept in
sync, and a reviewer will check.

- [ ] **Step 6: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/tests/conftest.py backend/tests/test_harness.py backend/pytest.ini \
        .github/workflows/ci.yml infra/github-actions/ci.yml
git commit -m "test: run the suite against real Postgres (ADR-0012)"
```

---

### Task 2: Declarative base and the five enums

**Files:**
- Create: `backend/app/db/base.py`
- Create: `backend/app/models/enums.py`
- Create: `backend/tests/test_enums.py`

**Interfaces:**
- Consumes: nothing
- Produces: `app.db.base.Base` (DeclarativeBase with naming convention);
  `app.models.enums.{Domain, Rating, MoodTag, EventSource, RecFeedback}` and
  `app.models.enums.enum_column(enum_cls: type[Enum], name: str) -> sqlalchemy.Enum`

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_enums.py`:

```python
"""The enums are the wire contract in docs/API_SPEC.md, so they are asserted, not assumed."""

from app.db.base import Base
from app.models.enums import Domain, EventSource, MoodTag, Rating, RecFeedback


def test_domain_values_match_the_data_model():
    assert [d.value for d in Domain] == ["movie", "music", "book", "restaurant", "recipe"]


def test_rating_values_match_the_data_model():
    assert [r.value for r in Rating] == ["loved", "liked", "neutral", "disliked"]


def test_mood_tag_values_match_the_data_model():
    # `null` in DATA_MODEL is column nullability, not a member.
    assert [m.value for m in MoodTag] == [
        "cozy",
        "energetic",
        "melancholic",
        "adventurous",
        "calm",
    ]


def test_event_source_includes_seed():
    # ADR-0010: onboarding picks are ordinary events marked at the source.
    assert [s.value for s in EventSource] == ["manual", "import", "seed"]


def test_rec_feedback_values_match_the_data_model():
    assert [f.value for f in RecFeedback] == ["like", "dislike", "skip"]


def test_metadata_has_a_naming_convention():
    # Set before the first migration: Alembic otherwise emits unnamed constraints,
    # and the first migration that alters one cannot name its target.
    convention = Base.metadata.naming_convention
    assert convention["ck"] == "ck_%(table_name)s_%(constraint_name)s"
    assert convention["pk"] == "pk_%(table_name)s"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_enums.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.db.base'`

- [ ] **Step 3: Write the implementation**

Create `backend/app/db/base.py`:

```python
"""Declarative base for every ORM model.

The naming convention is set here, before the first migration exists. Without it
Alembic emits unnamed CHECK and FK constraints, and the first migration that needs
to alter one has no name to target.
"""

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
```

Create `backend/app/models/enums.py`:

```python
"""The five enums from docs/DATA_MODEL.md — the single source of truth.

Stored as VARCHAR + CHECK rather than native Postgres ENUM types (ADR-0011), so
that enforcement lives in the database while values stay cheap to evolve.
"""

from enum import Enum

from sqlalchemy import Enum as SAEnum


class Domain(str, Enum):
    MOVIE = "movie"
    MUSIC = "music"
    BOOK = "book"
    RESTAURANT = "restaurant"
    RECIPE = "recipe"


class Rating(str, Enum):
    LOVED = "loved"
    LIKED = "liked"
    NEUTRAL = "neutral"
    DISLIKED = "disliked"


class MoodTag(str, Enum):
    COZY = "cozy"
    ENERGETIC = "energetic"
    MELANCHOLIC = "melancholic"
    ADVENTUROUS = "adventurous"
    CALM = "calm"


class EventSource(str, Enum):
    MANUAL = "manual"
    IMPORT = "import"
    SEED = "seed"


class RecFeedback(str, Enum):
    LIKE = "like"
    DISLIKE = "dislike"
    SKIP = "skip"


def enum_column(enum_cls: type[Enum], name: str) -> SAEnum:
    """A VARCHAR + CHECK column for `enum_cls`.

    Three arguments carry weight here, and dropping any one of them fails quietly:

    `create_constraint=True` is what actually emits the CHECK. In SQLAlchemy 2.0 it
    defaults to False (it was True in 1.3), so `native_enum=False` alone gives a bare
    VARCHAR with no database-level enforcement at all - exactly the silent erosion
    ADR-0011 exists to prevent.

    `values_callable` controls what gets stored. Without it SQLAlchemy persists the
    Python member *name* (`LOVED`) rather than its value (`loved`), and the wire
    contract in docs/API_SPEC.md silently stops matching what is in the database.

    `native_enum=False` keeps this a VARCHAR + CHECK rather than a native Postgres
    ENUM type, so values stay cheap to evolve (ADR-0011).
    """
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        values_callable=lambda cls: [member.value for member in cls],
        validate_strings=True,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PY -m pytest tests/test_enums.py -v`
Expected: PASS — 6 tests.

- [ ] **Step 5: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/app/db/base.py backend/app/models/enums.py backend/tests/test_enums.py
git commit -m "feat: declarative base with naming convention, and the five enums (ADR-0011)"
```

---

### Task 3: The four tables

**Files:**
- Create: `backend/app/models/user.py`
- Create: `backend/app/models/item.py`
- Create: `backend/app/models/event.py`
- Create: `backend/app/models/recommendation.py`
- Modify: `backend/app/models/__init__.py`
- Modify: `backend/tests/conftest.py` (add the `db_session` fixture and schema creation)
- Create: `backend/tests/test_schema.py`

**Interfaces:**
- Consumes: `app.db.base.Base`, `app.models.enums.{Domain, Rating, MoodTag, EventSource,
  RecFeedback, enum_column}`
- Produces: `app.models.{User, Item, Event, Recommendation}`, all exported from
  `app.models`; pytest fixture `db_session` (function-scoped `AsyncSession`, rolled back)

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_schema.py`:

```python
"""The schema enforces the data model at the database, not only in Pydantic.

docs/DATA_MODEL.md calls the domain enum load-bearing: "letting callers invent
domains would erode it silently." These tests are what make that true.
"""

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.models import Event, Item, User
from app.models.enums import Domain, EventSource, Rating


async def _an_item(session, external_id: str = "tt0072890") -> Item:
    item = Item(
        domain=Domain.MOVIE,
        title="Barry Lyndon",
        raw_metadata={"year": 1975},
        external_id=external_id,
    )
    session.add(item)
    await session.flush()
    return item


async def test_an_invented_domain_is_rejected_by_the_database(db_session):
    # Deliberately bypasses the ORM: ingestion jobs and psql sessions do too.
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO items (item_id, domain, title, raw_metadata, external_id,"
                " last_updated) VALUES (:id, 'podcast', 'x', '{}', 'x', now())"
            ),
            {"id": uuid.uuid4()},
        )


async def test_domain_and_external_id_are_unique_together(db_session):
    await _an_item(db_session, external_id="tt0072890")
    with pytest.raises(IntegrityError):
        await _an_item(db_session, external_id="tt0072890")


async def test_the_same_external_id_is_allowed_in_a_different_domain(db_session):
    await _an_item(db_session, external_id="shared")
    book = Item(
        domain=Domain.BOOK,
        title="Barry Lyndon",
        raw_metadata={},
        external_id="shared",
    )
    db_session.add(book)
    await db_session.flush()  # must not raise


async def test_enums_are_stored_as_their_lowercase_values(db_session):
    # ADR-0011: without values_callable this stores 'MOVIE' and 'LOVED', and the
    # wire contract in docs/API_SPEC.md quietly stops matching the database.
    user = User()
    db_session.add(user)
    item = await _an_item(db_session)
    db_session.add(
        Event(
            user_id=user.user_id,
            domain=Domain.MOVIE,
            item_id=item.item_id,
            rating=Rating.LOVED,
            source=EventSource.SEED,
        )
    )
    await db_session.flush()
    row = (
        await db_session.execute(text("SELECT domain, rating, source FROM events"))
    ).one()
    assert tuple(row) == ("movie", "loved", "seed")


async def test_an_event_requires_a_real_user(db_session):
    # ADR-0003: user_id is a real foreign key on every behavioural table.
    item = await _an_item(db_session)
    db_session.add(
        Event(
            user_id=uuid.uuid4(),
            domain=Domain.MOVIE,
            item_id=item.item_id,
            rating=Rating.LIKED,
            source=EventSource.MANUAL,
        )
    )
    with pytest.raises(IntegrityError):
        await db_session.flush()


async def test_mood_tag_is_nullable(db_session):
    # docs/DATA_MODEL.md: "Null is meaningful: the user skipped the check-in."
    user = User()
    db_session.add(user)
    item = await _an_item(db_session)
    event = Event(
        user_id=user.user_id,
        domain=Domain.MOVIE,
        item_id=item.item_id,
        rating=Rating.NEUTRAL,
        mood_tag=None,
        source=EventSource.MANUAL,
    )
    db_session.add(event)
    await db_session.flush()
    assert event.mood_tag is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_schema.py -v`
Expected: FAIL — `ImportError: cannot import name 'Event' from 'app.models'`

- [ ] **Step 3: Write the models**

Create `backend/app/models/user.py`:

```python
"""The `users` table. See docs/DATA_MODEL.md."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # 2-4 centroids in embedding space. Null until Phase 2.
    taste_cluster_centroids: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
```

Create `backend/app/models/item.py`:

```python
"""The `items` table: catalog-level and shared across users."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import Domain, enum_column


class Item(Base):
    __tablename__ = "items"
    # Unnamed on purpose: the naming convention in app/db/base.py generates
    # uq_items_domain_external_id, so migrations have a stable target.
    __table_args__ = (UniqueConstraint("domain", "external_id"),)

    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    domain: Mapped[Domain] = mapped_column(enum_column(Domain, "domain"), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    # Whatever the source API returned, unflattened.
    raw_metadata: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    # Point id in the vector store; null until embedded.
    embedding_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    external_id: Mapped[str] = mapped_column(Text, nullable=False)
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
```

Create `backend/app/models/event.py`:

```python
"""The `events` table: one unified shape for all five domains."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, func, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import Domain, EventSource, MoodTag, Rating, enum_column


class Event(Base):
    __tablename__ = "events"
    # The taste vector, the drift trajectory and the dashboard all read a user's
    # events in time order.
    __table_args__ = (
        Index("ix_events_user_id_timestamp", "user_id", text("timestamp DESC")),
    )

    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.user_id"), nullable=False
    )
    # Denormalized from the item for query speed and for auditability if an item
    # is later re-domained.
    domain: Mapped[Domain] = mapped_column(enum_column(Domain, "domain"), nullable=False)
    item_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("items.item_id"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    rating: Mapped[Rating] = mapped_column(enum_column(Rating, "rating"), nullable=False)
    # Null is meaningful: the user skipped the check-in.
    mood_tag: Mapped[MoodTag | None] = mapped_column(
        enum_column(MoodTag, "mood_tag"), nullable=True
    )
    source: Mapped[EventSource] = mapped_column(
        enum_column(EventSource, "event_source"),
        nullable=False,
        default=EventSource.MANUAL,
    )
```

Create `backend/app/models/recommendation.py`:

```python
"""The `recommendations` table: logged at serve time so the bandit can learn."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import Domain, RecFeedback, enum_column


class Recommendation(Base):
    __tablename__ = "recommendations"

    rec_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.user_id"), nullable=False
    )
    domain: Mapped[Domain] = mapped_column(enum_column(Domain, "domain"), nullable=False)
    item_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("items.item_id"), nullable=False
    )
    score: Mapped[float] = mapped_column(Float, nullable=False)
    # Position shown; position bias matters when this becomes training data.
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    shown_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # Null means shown but not yet acted on - not the same as a skip.
    feedback: Mapped[RecFeedback | None] = mapped_column(
        enum_column(RecFeedback, "rec_feedback"), nullable=True
    )
```

Replace `backend/app/models/__init__.py`:

```python
"""ORM models. Importing this package registers every table on Base.metadata,
which is what lets Alembic autogenerate see the full schema."""

from app.models.event import Event
from app.models.item import Item
from app.models.recommendation import Recommendation
from app.models.user import User

__all__ = ["Event", "Item", "Recommendation", "User"]
```

- [ ] **Step 4: Add schema creation and the session fixture**

Append to `backend/tests/conftest.py`, and add the imports at the top of the file:

```python
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.models  # noqa: F401  - registers every table on Base.metadata
from app.db.base import Base
```

```python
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
async def db_session(db_engine, _schema):
    """A session inside a transaction that is always rolled back."""
    async with db_engine.connect() as conn:
        transaction = await conn.begin()
        maker = async_sessionmaker(bind=conn, expire_on_commit=False)
        async with maker() as session:
            yield session
        await transaction.rollback()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `PY -m pytest tests/test_schema.py -v`
Expected: PASS — 6 tests.

Then run the whole suite: `PY -m pytest -q`. Expected: all green.

- [ ] **Step 6: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/app/models backend/tests/conftest.py backend/tests/test_schema.py
git commit -m "feat: users, items, events and recommendations tables"
```

---

### Task 4: Alembic migrations

**Files:**
- Create: `backend/alembic.ini`
- Create: `backend/migrations/env.py`
- Create: `backend/migrations/script.py.mako`
- Create: `backend/migrations/versions/` (generated migration lands here)
- Create: `backend/tests/test_migrations.py`

**Interfaces:**
- Consumes: `app.db.base.Base`, `app.models` (all four models), `app.config.get_settings`
- Produces: a migration reaching `head` that matches `Base.metadata` exactly

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_migrations.py`:

```python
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
```

- [ ] **Step 2: Add the migration-database fixture**

Append to `backend/tests/conftest.py`:

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `PY -m pytest tests/test_migrations.py -v`
Expected: FAIL — alembic exits non-zero, `No config file 'alembic.ini' found`

- [ ] **Step 4: Scaffold Alembic**

Run from `backend/`: `PY -m alembic init -t async migrations`

This generates `alembic.ini`, `migrations/env.py`, and `migrations/script.py.mako`. Then edit
`backend/alembic.ini` — find the `sqlalchemy.url` line and blank it, since the URL comes from
settings:

```ini
sqlalchemy.url =
```

Replace the body of `backend/migrations/env.py` with:

```python
"""Alembic environment, wired to the application settings rather than alembic.ini."""

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

import app.models  # noqa: F401  - registers every table on Base.metadata
from app.config import get_settings
from app.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# TEST_DATABASE_URL wins when present so the suite never migrates the dev database.
config.set_main_option(
    "sqlalchemy.url",
    os.environ.get("DATABASE_URL") or get_settings().database_url,
)

target_metadata = Base.metadata


def do_run_migrations(connection: Connection) -> None:
    """Configure and run inside ONE sync context.

    Alembic's context is bound to a specific connection and its transaction.
    Splitting configure and run_migrations across two run_sync calls leaves the
    migrations outside the transaction that was configured for them.
    """
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
```

- [ ] **Step 5: Generate the first migration**

Run from `backend/`, with `docker compose up -d` already running:

```bash
PY -m alembic revision --autogenerate -m "initial schema"
```

Open the generated file in `backend/migrations/versions/`. Verify by eye that it contains:
- four `op.create_table` calls: `users`, `items`, `events`, `recommendations`
- `sa.CheckConstraint` entries for every enum column, **not** `postgresql.ENUM` (ADR-0011)
- `sa.UniqueConstraint('domain', 'external_id', name='uq_items_domain_external_id')`
- `op.create_index('ix_events_user_id_timestamp', ...)`
- a `downgrade()` that drops all four tables

If any enum rendered as `postgresql.ENUM`, `values_callable` or `native_enum=False` is missing from
`enum_column` — fix Task 2 rather than hand-editing the migration.

- [ ] **Step 6: Run tests to verify they pass**

Run: `PY -m pytest tests/test_migrations.py -v`
Expected: PASS — 2 tests.

Then the whole suite: `PY -m pytest -q`. Expected: all green.

- [ ] **Step 7: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/alembic.ini backend/migrations backend/tests/test_migrations.py
git commit -m "feat: alembic migrations for the initial schema"
```

---

### Task 5: Async session dependency

**Files:**
- Create: `backend/app/db/session.py`
- Create: `backend/tests/test_session.py`

**Interfaces:**
- Consumes: `app.config.get_settings`
- Produces: `app.db.session.get_engine() -> AsyncEngine`,
  `app.db.session.get_session() -> AsyncGenerator[AsyncSession, None]` (a FastAPI dependency),
  `app.db.session.dispose_engine() -> None`

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_session.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_session.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.db.session'`

- [ ] **Step 3: Write the implementation**

Create `backend/app/db/session.py`:

```python
"""Async engine, sessionmaker, and the FastAPI session dependency.

The engine is created lazily rather than at import time so that importing the app
does not require a reachable database - tests, `--help`, and CI lint all do that.
"""

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
    return _engine


def _get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _sessionmaker


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _sessionmaker = None


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """One session per request, committed on success and rolled back on failure."""
    async with _get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
```

- [ ] **Step 4: Point the tests at the test database**

Add to `backend/tests/conftest.py` — an autouse fixture, so no test can accidentally write to the
development database:

```python
@pytest.fixture(autouse=True, scope="session")
def _use_the_test_database():
    """Every test runs against wend_test, never the development database."""
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
```

with `from app.config import get_settings` added to the imports.

- [ ] **Step 5: Run tests to verify they pass**

Run: `PY -m pytest tests/test_session.py -v`
Expected: PASS — 2 tests. Then `PY -m pytest -q` — all green.

- [ ] **Step 6: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/app/db/session.py backend/tests/test_session.py backend/tests/conftest.py
git commit -m "feat: async session dependency"
```

---

### Task 6: `get_current_user()`

The one place a user identity is resolved (ADR-0003). Read the "Spec clarification" section at the
top of this plan before starting — the development fallback is a deliberate choice.

**Files:**
- Create: `backend/app/api/deps.py`
- Create: `backend/tests/test_identity.py`
- Modify: `backend/tests/conftest.py` (add the `identity_client` fixture)

**Interfaces:**
- Consumes: `app.db.session.get_session`, `app.models.User`, `app.config.get_settings`
- Produces: `app.api.deps.COOKIE_NAME: str = "wend_uid"`,
  `app.api.deps.get_current_user(...) -> uuid.UUID` (a FastAPI dependency)

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_identity.py`:

```python
"""Cookie identity: one function resolves it, and it behaves under every branch."""

import uuid

import pytest
from sqlalchemy import func, select

from app.api.deps import COOKIE_NAME
from app.config import get_settings
from app.models import Event, Item, User
from app.models.enums import Domain, EventSource, Rating


@pytest.fixture(autouse=True)
def _not_development(monkeypatch):
    """Default these tests to the minting branch.

    `.env` sets WEND_ENV=development, so without this every anonymous request
    would take the seeded-user fallback and the minting branch - the one that
    actually runs in production - would never be exercised.
    """
    monkeypatch.setattr(get_settings(), "wend_env", "test", raising=False)


async def test_a_first_visit_mints_a_cookie_and_a_user(identity_client, db_session):
    before = await db_session.scalar(select(func.count()).select_from(User))
    response = await identity_client.get("/probe")
    assert response.status_code == 200
    assert COOKIE_NAME in response.cookies
    after = await db_session.scalar(select(func.count()).select_from(User))
    assert after == before + 1


async def test_the_cookie_is_httponly_and_lax(identity_client):
    response = await identity_client.get("/probe")
    header = response.headers["set-cookie"]
    assert "HttpOnly" in header
    assert "SameSite=lax" in header.replace("samesite", "SameSite")


async def test_the_same_cookie_resolves_to_the_same_user(identity_client):
    first = await identity_client.get("/probe")
    user_id = first.json()["user_id"]
    second = await identity_client.get("/probe", cookies={COOKIE_NAME: user_id})
    assert second.json()["user_id"] == user_id


async def test_two_cookies_are_two_different_users(identity_client):
    a = str(uuid.uuid4())
    b = str(uuid.uuid4())
    first = await identity_client.get("/probe", cookies={COOKIE_NAME: a})
    second = await identity_client.get("/probe", cookies={COOKIE_NAME: b})
    assert first.json()["user_id"] != second.json()["user_id"]


async def test_one_users_events_are_not_visible_to_another(identity_client, db_session):
    # The point of ADR-0003's foreign keys. Asserted at the database because 1A
    # owns no HTTP surface that reads events - that arrives in slice 1B.
    a = uuid.UUID((await identity_client.get("/probe", cookies={COOKIE_NAME: str(uuid.uuid4())})).json()["user_id"])
    b = uuid.UUID((await identity_client.get("/probe", cookies={COOKIE_NAME: str(uuid.uuid4())})).json()["user_id"])
    item = Item(domain=Domain.MOVIE, title="Stalker", raw_metadata={}, external_id="tt0079944")
    db_session.add(item)
    await db_session.flush()
    db_session.add(
        Event(
            user_id=a,
            domain=Domain.MOVIE,
            item_id=item.item_id,
            rating=Rating.LOVED,
            source=EventSource.MANUAL,
        )
    )
    await db_session.flush()

    b_events = await db_session.scalar(
        select(func.count()).select_from(Event).where(Event.user_id == b)
    )
    assert b_events == 0


async def test_a_cookie_whose_user_row_is_gone_is_recovered(identity_client):
    orphan = str(uuid.uuid4())
    response = await identity_client.get("/probe", cookies={COOKIE_NAME: orphan})
    assert response.status_code == 200
    assert response.json()["user_id"] == orphan


async def test_a_malformed_cookie_does_not_500(identity_client):
    response = await identity_client.get("/probe", cookies={COOKIE_NAME: "not-a-uuid"})
    assert response.status_code == 200
    # A fresh identity was minted rather than the request failing.
    uuid.UUID(response.json()["user_id"])


async def test_development_falls_back_to_the_seeded_user(identity_client, monkeypatch):
    # ADR-0003: "falls back to a seeded dev user". See the Spec clarification
    # section of the plan - delete this test if "always mint" is preferred.
    settings = get_settings()
    monkeypatch.setattr(settings, "wend_env", "development", raising=False)
    response = await identity_client.get("/probe")
    assert response.json()["user_id"] == settings.wend_seeded_user_id
```

- [ ] **Step 2: Add the probe fixture**

Append to `backend/tests/conftest.py`:

```python
@pytest_asyncio.fixture
async def identity_client(db_session):
    """A throwaway app exposing one route behind get_current_user.

    1A owns no HTTP surface of its own - POST /events arrives in slice 1B - so the
    dependency is exercised through a probe route rather than by inventing an
    endpoint that docs/API_SPEC.md does not describe.
    """
    import uuid as _uuid

    from fastapi import Depends, FastAPI
    from httpx import ASGITransport, AsyncClient

    from app.api.deps import get_current_user
    from app.db.session import get_session

    probe_app = FastAPI()

    @probe_app.get("/probe")
    async def probe(user_id: _uuid.UUID = Depends(get_current_user)) -> dict:
        return {"user_id": str(user_id)}

    async def _override_session():
        yield db_session

    probe_app.dependency_overrides[get_session] = _override_session
    transport = ASGITransport(app=probe_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
```

- [ ] **Step 3: Run test to verify it fails**

Run: `PY -m pytest tests/test_identity.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.api.deps'`

- [ ] **Step 4: Write the implementation**

Create `backend/app/api/deps.py`:

```python
"""The only place in the system where a user identity is resolved.

ADR-0003 makes this load-bearing: every service function below takes `user_id` as
an explicit parameter, every behavioural table carries it as a real foreign key,
and no module-level current-user global exists. tests/test_discipline.py enforces
that rather than trusting it. Adding OAuth later rewrites this function and
nothing beneath it.
"""

import uuid

from fastapi import Depends, Request, Response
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
    session: AsyncSession = Depends(get_session),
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
        )

    if await session.get(User, user_id) is None:
        session.add(User(user_id=user_id))
        await session.flush()

    return user_id
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `PY -m pytest tests/test_identity.py -v`
Expected: PASS — 8 tests. Then `PY -m pytest -q` — all green.

- [ ] **Step 6: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/app/api/deps.py backend/tests/test_identity.py backend/tests/conftest.py
git commit -m "feat: cookie identity resolved in exactly one place (ADR-0003)"
```

---

### Task 7: Seeded user provisioning, development only

**Files:**
- Create: `backend/app/db/seed.py`
- Modify: `backend/app/main.py`
- Create: `backend/tests/test_seed.py`

**Interfaces:**
- Consumes: `app.db.session.get_engine`, `app.config.get_settings`, `app.models.User`
- Produces: `app.db.seed.ensure_seeded_user(session: AsyncSession) -> None`

- [ ] **Step 1: Write the failing test**

Create `backend/tests/test_seed.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_seed.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.db.seed'`

- [ ] **Step 3: Write the implementation**

Create `backend/app/db/seed.py`:

```python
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
```

Modify `backend/app/main.py` — add the imports and the lifespan, and pass it to `FastAPI(...)`:

```python
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.seed import ensure_seeded_user
from app.db.session import dispose_engine, get_engine


async def seed_if_development(session: AsyncSession) -> None:
    """Extracted so the environment gate itself is testable."""
    if get_settings().wend_env == "development":
        await ensure_seeded_user(session)


@asynccontextmanager
async def lifespan(app: FastAPI):
    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        await seed_if_development(session)
        await session.commit()
    yield
    await dispose_engine()
```

and change the app construction to:

```python
app = FastAPI(
    title="Wend API",
    description="Cross-domain, mood-aware personal taste dashboard.",
    version="0.1.0",
    lifespan=lifespan,
)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PY -m pytest tests/test_seed.py -v`
Expected: PASS — 3 tests.

Then confirm `test_health.py` still passes — it constructs a `TestClient`, which now runs the
lifespan and therefore touches the database: `PY -m pytest tests/test_health.py -v`.

- [ ] **Step 5: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/app/db/seed.py backend/app/main.py backend/tests/test_seed.py
git commit -m "feat: seed the dev user at startup, development only"
```

---

### Task 8: The ADR-0003 discipline test

ADR-0003 says the multi-user discipline "does not depend on memory." This task is what makes that
sentence true.

**Files:**
- Create: `backend/tests/test_discipline.py`

**Interfaces:**
- Consumes: nothing (a source scan, not a runtime test)
- Produces: nothing

- [ ] **Step 1: Write the test — it should fail if the codebase is wrong, pass if it is right**

Create `backend/tests/test_discipline.py`:

```python
"""ADR-0003: identity resolves in exactly one place, and stays that way.

This is a source scan rather than a runtime assertion because the property being
protected is architectural. It is the kind of rule that decays silently during a
refactor, which is precisely why it is not left to memory.
"""

from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"

# config.py declares the setting; seed.py provisions the row; deps.py is the single
# resolution point ADR-0003 describes. Nothing else may name it.
ALLOWED = {
    "app/config.py",
    "app/db/seed.py",
    "app/api/deps.py",
}

NEEDLES = ("wend_seeded_user_id", "WEND_SEEDED_USER_ID")


def _python_sources() -> list[Path]:
    return sorted(APP.rglob("*.py"))


def test_the_seeded_user_is_named_in_only_three_places():
    offenders = []
    for path in _python_sources():
        rel = "app/" + path.relative_to(APP).as_posix()
        if rel in ALLOWED:
            continue
        text = path.read_text(encoding="utf-8")
        if any(needle in text for needle in NEEDLES):
            offenders.append(rel)
    assert offenders == [], (
        "ADR-0003: the seeded user must not be referenced outside "
        f"{sorted(ALLOWED)}. Found in: {offenders}"
    )


def test_no_module_defines_a_current_user_global():
    # The failure this prevents: a module-level CURRENT_USER that quietly makes
    # every service function single-user, which is invisible until the beta cohort.
    offenders = []
    for path in _python_sources():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("CURRENT_USER", "current_user =", "CURRENT_USER_ID")):
                offenders.append(f"{path.name}:{lineno}")
    assert offenders == [], f"ADR-0003: no module-level current user. Found: {offenders}"


def test_get_current_user_exists_where_the_adr_says_it_does():
    source = (APP / "api" / "deps.py").read_text(encoding="utf-8")
    assert "async def get_current_user(" in source
```

- [ ] **Step 2: Run the test to verify it passes, then verify it can fail**

Run: `PY -m pytest tests/test_discipline.py -v`
Expected: PASS — 3 tests.

A test that cannot fail is not a test. Temporarily add `WEND_SEEDED_USER_ID = "x"` to
`backend/app/db/session.py`, re-run, and confirm `test_the_seeded_user_is_named_in_only_three_places`
FAILS naming `app/db/session.py`. Then remove the line and confirm it passes again.

- [ ] **Step 3: Run the whole suite**

Run: `PY -m pytest -q`
Expected: all green — `test_health` (3), `test_harness` (2), `test_enums` (6), `test_schema` (6),
`test_migrations` (2), `test_session` (2), `test_identity` (8), `test_seed` (3),
`test_discipline` (3) = 35 tests.

- [ ] **Step 4: Lint, then commit**

```bash
PY -m ruff check . && PY -m black --check .
git add backend/tests/test_discipline.py
git commit -m "test: enforce the ADR-0003 identity discipline in CI"
```

---

## Done when

- `PY -m pytest -q` is green from a clean checkout after `docker compose up -d`
- `PY -m ruff check .` and `PY -m black --check .` both pass
- CI is green, with the Postgres service running the same suite
- `GET /health` still reports `"phase": 0` — 1A is not all of Phase 1
- `docs/DECISIONS.md` ADR-0000 is untouched: no re-ranker was trained by this slice

## Not in this slice

Stated so they read as scheduled rather than missed:

- **No HTTP surface.** `POST /api/v1/events` and `GET /api/v1/items/search` are slice 1B. The probe
  route in `identity_client` is a test fixture and must not migrate into `app/`.
- **ADR-0010 has no test yet.** The seed-weight decay (`α = k / (k + n_real)`) belongs to the
  taste-vector service in slice 1E, and the changepoint seed-exclusion to Phase 2. Both need
  enforcement tests in the slice that introduces them, in the manner Task 8 establishes.
- **No Qdrant.** The vector store arrives in slice 1D.
