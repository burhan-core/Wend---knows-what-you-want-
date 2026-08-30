# Slice 1A — Persistence foundation

*Design, 2026-08-18. Status: awaiting review.*

## What this slice is

The database layer everything else in Phase 1 stands on: SQLAlchemy models for the four tables in
`docs/DATA_MODEL.md`, Alembic migrations, an async session dependency, and the single
`get_current_user()` function that ADR-0003 makes load-bearing.

It is deliberately the smallest slice with no upstream dependency. It needs no API key, no 400MB
model download, and no running Qdrant, so it can be built and tested offline — and it is where the
ADR-0003 discipline gets its enforcement test written, while the codebase is still small enough
that writing it is easy.

## Why Phase 1 is being sliced at all

`ARCHITECTURE.md` states Phase 1 in one sentence — "embed items, taste vector as weighted average
of liked embeddings, ANN retrieval re-ranked by the Phase 0 artifact." That sentence contains six
independently-specifiable subsystems. They are built in dependency order, each with its own spec:

| Slice | Contents | Blocked by |
|---|---|---|
| **1A** | models, migrations, session, `get_current_user()` | — |
| 1B | `POST /events`, `GET /items/search` (local catalog only) | 1A |
| 1C | TMDB/Spotify/Books/Yelp clients, normalization, refresh cron | 1A + API keys |
| 1D | embedding service, Qdrant collection bootstrap, backfill | 1C |
| 1E | taste vector, ADR-0010 seed decay | 1D |
| 1F | ANN retrieval, ranking, `GET /dashboard`, `GET /recommendations` | 1E + a ranker |

This document covers **1A only**.

## Two documentation inconsistencies this slice surfaces

Neither is fixed here — both are recorded so the phase log stays honest, and both should be settled
before 1C and 1F respectively.

1. **`README.md` calls ingestion "Phase 2".** `ARCHITECTURE.md` defines Phase 2 as changepoint
   detection. Catalog ingestion is a Phase 1 prerequisite — Phase 1 cannot embed items it does not
   have. What is genuinely Phase 2+ is the Spotify *user-history import*, a different thing sharing
   a word. One of the two documents is wrong.
2. **Phase 1 depends on a Phase 0 artifact that does not exist.** `ml/` is empty and ADR-0000
   records no loaded re-ranker. Slice 1F must either wait on Phase 0 training or ship ranked by raw
   cosine similarity, with the re-ranker slotting in behind the same interface later.

## Decisions

**Enums are VARCHAR + CHECK, not native Postgres ENUM types.** `SQLAlchemy Enum(native_enum=False)`
emits exactly this. `docs/DATA_MODEL.md` calls the `domain` enum load-bearing — "letting callers
invent domains would erode it silently" — so enforcement must live in the database, not only in
Pydantic, where an ingestion job or a `psql` session could bypass it. Native ENUM types would give
stronger typing at the cost of `ALTER TYPE ADD VALUE` not running inside a transaction alongside
its use, forcing Alembic autocommit blocks; renaming or removing a value means recreating the type
and rewriting every column that uses it. `event_source` gained a value only days into the project
(ADR-0010) and `domain` may yet grow, so cheap evolution is worth more here than type strength.

**Enums map with `values_callable`.** Without it SQLAlchemy persists the Python member *name*
(`LOVED`) rather than its value (`loved`), and the wire contract in `docs/API_SPEC.md` silently
stops matching what is stored. This is a one-argument mistake that is invisible until it is
expensive, so it is called out here rather than left to implementation.

**A `MetaData` naming convention is set before the first migration.** Alembic autogenerate emits
unnamed CHECK and FK constraints otherwise, and the first migration that alters one cannot name its
target. Retrofitting a convention after tables exist means a migration that renames every
constraint in the schema.

**Tests run against real Postgres, not SQLite.** The schema uses `jsonb`, `uuid`, and CHECK
constraints, and the driver is `asyncpg`. Under aiosqlite, `jsonb` degrades to JSON text and uuid
handling differs, so the migrations passing in CI would not be the ones production runs — on the
one slice whose entire purpose is the schema. Cost accepted: tests require Docker running locally,
and the CI backend job grows a Postgres service.

**The seeded user is provisioned at startup in development only, not by a data migration.** A data
migration would place a development fixture permanently into the production database. Real users
get their rows from cookie minting; the seeded id exists so local development and tests have a
stable identity. The ensure is idempotent.

## Schema

As specified in `docs/DATA_MODEL.md`, with these implementation details:

- `users`, `items`, `events`, `recommendations`; all timestamps `timezone=True`
- `items`: unique constraint on `(domain, external_id)`
- `events`: index on `(user_id, timestamp DESC)` — the taste vector, drift trajectory, and
  dashboard all read a user's events in time order
- every behavioural table carries `user_id` as a real foreign key, never DB-defaulted (ADR-0003)
- the five enums live in one module, `app/models/enums.py`, as the single source of truth

## Identity

`get_current_user()` in `app/api/deps.py` is the only place a user identity is resolved.

- cookie absent, development → fall back to the seeded dev user (ADR-0003), so local work has a
  stable identity across browsers and restarts
- cookie absent, any other environment → mint uuid4
- either way, upsert the resulting id's `users` row and set `wend_uid` (`httponly`, `samesite=lax`)
- cookie present, row missing → recreate the row rather than raising
- returns `user_id`; every service function below it takes `user_id` as an explicit parameter

## Test plan

Written and failing before any implementation exists (ADR-0008). A test that fails on a collection
or import error has not yet failed for the right reason — each must fail on an assertion or a
missing table.

**`test_schema.py`**

- `alembic upgrade head` then `downgrade base` round-trips clean
- the CHECK constraint rejects an invented domain at the database level — this is the test that
  makes DATA_MODEL's "erode it silently" claim true rather than aspirational
- `(domain, external_id)` uniqueness is enforced
- enum columns persist lowercase values matching `docs/API_SPEC.md`, not Python member names

**`test_identity.py`**

- a first request with no cookie sets `wend_uid` and creates exactly one `users` row
- a second request carrying that cookie resolves to the same `user_id`
- two different cookies produce two different users, and neither sees the other's events
- a cookie whose user row is missing is recovered, not a 500

**`test_discipline.py`**

- a source scan asserting no module outside `app/api/deps.py` references the seeded-user setting.
  ADR-0003 says this discipline "does not depend on memory" — this test is what makes that
  sentence true

**Fixtures (`conftest.py`)** — session-scoped engine against `wend_test`, function-scoped session
in a transaction rolled back after each test, and a `TestClient` wired to that session.

## Scheduled gaps

Stated so they read as scheduled rather than overlooked:

- **ADR-0010 is untested by this slice.** The seed-weight decay (`α = k / (k + n_real)`) lives in
  the taste-vector service (1E) and the changepoint seed-exclusion in Phase 2. Neither exists yet.
  Both are rules that decay quietly under refactoring, so both need enforcement tests in the slice
  that introduces them, in the manner ADR-0003 established.
- **`CURRENT_PHASE` stays 0.** 1A is not all of Phase 1, and `test_health.py` asserts the value. It
  flips to 1 when 1F lands, not before.

## CI

The backend job gains a `services: postgres` block (image `postgres:16-alpine`, health-checked) and
`DATABASE_URL` pointing at `wend_test` in the test environment. Local development points at the
existing compose instance on port 5433 (ADR-0009).

## Files

```
backend/app/db/base.py                     DeclarativeBase + MetaData naming convention
backend/app/db/session.py                  async engine, async_sessionmaker, get_session()
backend/app/models/enums.py                the five enums
backend/app/models/{user,item,event,recommendation}.py
backend/app/api/deps.py                    get_current_user()
backend/alembic.ini
backend/migrations/                        env.py wired to Settings.database_url
backend/tests/conftest.py
backend/tests/test_{schema,identity,discipline}.py
.github/workflows/ci.yml                   postgres service + DATABASE_URL
infra/github-actions/ci.yml                kept in sync
```

## References

ADR-0001 (Python 3.12) · ADR-0003 (seeded user + cookie identity) · ADR-0008 (test-first,
phase-gated) · ADR-0009 (ports 5433/8001) · ADR-0010 (cold start as a prior) · ADR-0011 (enums as
VARCHAR + CHECK) · ADR-0012 (tests against real Postgres) · `docs/DATA_MODEL.md` ·
`docs/API_SPEC.md`
