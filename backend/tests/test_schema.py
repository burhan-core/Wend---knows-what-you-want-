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
