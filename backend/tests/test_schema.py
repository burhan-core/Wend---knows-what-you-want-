"""The schema enforces the data model at the database, not only in Pydantic.

docs/DATA_MODEL.md calls the domain enum load-bearing: "letting callers invent
domains would erode it silently." These tests are what make that true.
"""

import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.models import Event, Item, Recommendation, User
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
    row = (await db_session.execute(text("SELECT domain, rating, source FROM events"))).one()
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


async def _a_user_and_item(session) -> tuple[uuid.UUID, uuid.UUID]:
    user = User()
    session.add(user)
    item = await _an_item(session, external_id=f"chk-{uuid.uuid4()}")
    await session.flush()
    return user.user_id, item.item_id


@pytest.mark.parametrize(
    ("sql", "params_extra"),
    [
        pytest.param(
            "INSERT INTO events (event_id, user_id, domain, item_id, rating, source)"
            " VALUES (:id, :user_id, 'movie', :item_id, 'ecstatic', 'manual')",
            {},
            id="events.rating",
        ),
        pytest.param(
            "INSERT INTO events (event_id, user_id, domain, item_id, rating, mood_tag, source)"
            " VALUES (:id, :user_id, 'movie', :item_id, 'loved', 'furious', 'manual')",
            {},
            id="events.mood_tag",
        ),
        pytest.param(
            "INSERT INTO events (event_id, user_id, domain, item_id, rating, source)"
            " VALUES (:id, :user_id, 'movie', :item_id, 'loved', 'other')",
            {},
            id="events.source",
        ),
    ],
)
async def test_an_invented_events_enum_value_is_rejected(db_session, sql, params_extra):
    # ADR-0011's database-level enforcement is claimed for every enum column, not
    # just items.domain -- this proves it for events.rating, events.mood_tag, and
    # events.source too.
    user_id, item_id = await _a_user_and_item(db_session)
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(sql),
            {"id": uuid.uuid4(), "user_id": user_id, "item_id": item_id, **params_extra},
        )


async def test_an_invented_recommendation_feedback_is_rejected(db_session):
    user_id, item_id = await _a_user_and_item(db_session)
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO recommendations (rec_id, user_id, domain, item_id, score, rank,"
                " feedback) VALUES (:id, :user_id, 'movie', :item_id, 0.5, 1, 'meh')"
            ),
            {"id": uuid.uuid4(), "user_id": user_id, "item_id": item_id},
        )


async def test_recommendation_round_trips_its_fks_and_scoring_fields(db_session):
    # docs/DATA_MODEL.md and ADR-0011 claim this table's shape but nothing else in
    # the suite ever inserts a row into it.
    user_id, item_id = await _a_user_and_item(db_session)
    rec = Recommendation(
        user_id=user_id,
        domain=Domain.MOVIE,
        item_id=item_id,
        score=0.87,
        rank=1,
    )
    db_session.add(rec)
    await db_session.flush()
    await db_session.refresh(rec)

    assert rec.user_id == user_id
    assert rec.item_id == item_id
    assert rec.score == pytest.approx(0.87)
    assert rec.rank == 1
    # docs/DATA_MODEL.md: null means shown-but-not-acted-on, distinct from a
    # recorded skip (RecFeedback.SKIP is a real, different value).
    assert rec.feedback is None


async def test_recommendation_requires_real_user_and_item_fks(db_session):
    with pytest.raises(IntegrityError):
        await db_session.execute(
            text(
                "INSERT INTO recommendations (rec_id, user_id, domain, item_id, score, rank)"
                " VALUES (:id, :user_id, 'movie', :item_id, 0.5, 1)"
            ),
            {"id": uuid.uuid4(), "user_id": uuid.uuid4(), "item_id": uuid.uuid4()},
        )


async def test_item_raw_metadata_round_trips_nested_jsonb(db_session):
    # jsonb is one of the stated justifications for ADR-0012 (real Postgres, not
    # SQLite); nothing previously asserted a read-back, only a write.
    nested = {
        "year": 1975,
        "genres": ["drama", "war"],
        "credits": {"director": "Stanley Kubrick", "cast": ["Ryan O'Neal"]},
        "ratings": [{"source": "imdb", "value": 8.1}, {"source": "rt", "value": 92}],
        "flags": {"franchise": False, "sequel": None},
    }
    item = Item(
        domain=Domain.MOVIE,
        title="Barry Lyndon",
        raw_metadata=nested,
        external_id="tt0072890-jsonb",
    )
    db_session.add(item)
    await db_session.flush()
    db_session.expunge(item)

    reloaded = await db_session.get(Item, item.item_id)
    assert reloaded.raw_metadata == nested


async def test_events_user_id_timestamp_index_exists_descending(db_session):
    # compare_metadata (test_migrations.py) catches drift between the models and
    # the migration, but not deletion from both at once. Assert the index is
    # actually present in the running database, DESC ordering included.
    row = await db_session.execute(
        text("SELECT indexdef FROM pg_indexes WHERE indexname = :name"),
        {"name": "ix_events_user_id_timestamp"},
    )
    indexdef = row.scalar_one()
    assert "user_id" in indexdef
    assert "DESC" in indexdef
    assert indexdef.index("user_id") < indexdef.index("DESC")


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


class TestTimestampsWithinOneTransaction:
    """Regression: events written in one transaction must be orderable.

    Postgres freezes now() at the start of the transaction, so a batch write
    stamps every row with a byte-identical time. The Phase 2 changepoint detector
    reads events in time order, and identical timestamps push the tiebreak onto a
    random uuid4 primary key - which shuffles the very series it is looking for
    structure in. This is not hypothetical: ADR-0010 onboarding picks and the
    Spotify history import both write batches.
    """

    async def test_events_in_one_transaction_get_distinct_timestamps(self, db_session):
        from app.models import Event, Item, User
        from app.models.enums import Domain, Rating

        user = User()
        item = Item(domain=Domain.MOVIE, title="T", external_id="clock:1")
        db_session.add_all([user, item])
        await db_session.flush()

        events = [
            Event(
                user_id=user.user_id,
                domain=Domain.MOVIE,
                item_id=item.item_id,
                rating=Rating.LOVED,
            )
            for _ in range(5)
        ]
        for event in events:
            db_session.add(event)
            await db_session.flush()
        for event in events:
            await db_session.refresh(event)

        stamps = [event.timestamp for event in events]
        assert len(set(stamps)) == len(stamps), "now() would collapse these to one instant"
        assert stamps == sorted(stamps), "timestamps must advance with insertion order"

    async def test_recommendations_in_one_transaction_get_distinct_timestamps(self, db_session):
        """A whole rail is logged in one transaction; now() would erase the order
        the rows were served in."""
        from app.models import Recommendation, User
        from app.models.enums import Domain

        user = User()
        db_session.add(user)
        await db_session.flush()
        item = await db_session.scalar(select(Item).limit(1))
        if item is None:
            item = Item(domain=Domain.MOVIE, title="R", external_id="clock:2")
            db_session.add(item)
            await db_session.flush()

        rows = []
        for rank in range(4):
            row = Recommendation(
                user_id=user.user_id,
                domain=Domain.MOVIE,
                item_id=item.item_id,
                score=0.5,
                rank=rank + 1,
            )
            db_session.add(row)
            await db_session.flush()
            rows.append(row)
        for row in rows:
            await db_session.refresh(row)

        stamps = [row.shown_at for row in rows]
        assert len(set(stamps)) == len(stamps)
