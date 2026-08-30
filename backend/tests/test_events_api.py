"""POST /api/v1/events - the one shape for all five domains (docs/API_SPEC.md)."""

import uuid

import pytest
from sqlalchemy import select

from app.models import Event, Item
from app.models.enums import Domain, EventSource, MoodTag, Rating


@pytest.fixture
async def movie(db_session) -> Item:
    item = Item(
        domain=Domain.MOVIE,
        title="Jeanne Dielman",
        external_id="tmdb:1234",
        raw_metadata={"year": 1975},
    )
    db_session.add(item)
    await db_session.flush()
    return item


async def test_logging_an_event_returns_201_and_the_stored_row(client, movie, db_session):
    response = await client.post(
        "/api/v1/events",
        json={
            "domain": "movie",
            "item_id": str(movie.item_id),
            "rating": "loved",
            "mood_tag": "melancholic",
            "source": "manual",
        },
    )
    assert response.status_code == 201
    body = response.json()

    # The response contract in docs/API_SPEC.md, field by field.
    assert set(body) == {
        "event_id",
        "user_id",
        "domain",
        "item_id",
        "timestamp",
        "rating",
        "mood_tag",
        "source",
    }
    assert body["domain"] == "movie"
    assert body["item_id"] == str(movie.item_id)
    assert body["rating"] == "loved"
    assert body["mood_tag"] == "melancholic"
    assert body["source"] == "manual"

    stored = await db_session.get(Event, uuid.UUID(body["event_id"]))
    assert stored is not None
    assert stored.rating is Rating.LOVED
    assert stored.mood_tag is MoodTag.MELANCHOLIC


async def test_the_timestamp_is_server_assigned_not_client_supplied(client, movie):
    response = await client.post(
        "/api/v1/events",
        json={
            "domain": "movie",
            "item_id": str(movie.item_id),
            "rating": "liked",
            "timestamp": "1999-01-01T00:00:00Z",
        },
    )
    assert response.status_code == 201
    assert not response.json()["timestamp"].startswith("1999")


async def test_mood_tag_may_be_omitted_entirely(client, movie):
    """Skipping the check-in is a legitimate outcome, not missing data."""
    response = await client.post(
        "/api/v1/events",
        json={"domain": "movie", "item_id": str(movie.item_id), "rating": "neutral"},
    )
    assert response.status_code == 201
    assert response.json()["mood_tag"] is None


async def test_mood_tag_may_be_explicitly_null(client, movie):
    response = await client.post(
        "/api/v1/events",
        json={
            "domain": "movie",
            "item_id": str(movie.item_id),
            "rating": "neutral",
            "mood_tag": None,
        },
    )
    assert response.status_code == 201
    assert response.json()["mood_tag"] is None


async def test_source_defaults_to_manual(client, movie):
    response = await client.post(
        "/api/v1/events",
        json={"domain": "movie", "item_id": str(movie.item_id), "rating": "liked"},
    )
    assert response.status_code == 201
    assert response.json()["source"] == "manual"


async def test_onboarding_picks_are_logged_as_seed(client, movie, db_session):
    """ADR-0010: taste seeding needs no endpoint of its own, just source=seed."""
    response = await client.post(
        "/api/v1/events",
        json={
            "domain": "movie",
            "item_id": str(movie.item_id),
            "rating": "loved",
            "source": "seed",
        },
    )
    assert response.status_code == 201
    stored = await db_session.get(Event, uuid.UUID(response.json()["event_id"]))
    assert stored.source is EventSource.SEED


@pytest.mark.parametrize(
    "field,value",
    [
        ("domain", "podcast"),
        ("rating", "ecstatic"),
        ("mood_tag", "hangry"),
        ("source", "telepathy"),
    ],
)
async def test_unknown_enum_values_are_422(client, movie, field, value):
    payload = {"domain": "movie", "item_id": str(movie.item_id), "rating": "loved"}
    payload[field] = value
    response = await client.post("/api/v1/events", json=payload)
    assert response.status_code == 422


async def test_an_unknown_item_is_404(client):
    response = await client.post(
        "/api/v1/events",
        json={"domain": "movie", "item_id": str(uuid.uuid4()), "rating": "loved"},
    )
    assert response.status_code == 404


async def test_a_domain_that_disagrees_with_the_item_is_422(client, movie):
    """`domain` is denormalized from the item; a disagreement would corrupt it."""
    response = await client.post(
        "/api/v1/events",
        json={"domain": "book", "item_id": str(movie.item_id), "rating": "loved"},
    )
    assert response.status_code == 422


async def test_the_event_is_attributed_to_the_cookie_user(client, movie, db_session):
    cookie = str(uuid.uuid4())
    client.cookies.set("wend_uid", cookie)
    response = await client.post(
        "/api/v1/events",
        json={"domain": "movie", "item_id": str(movie.item_id), "rating": "loved"},
    )
    assert response.status_code == 201
    assert response.json()["user_id"] == cookie

    stored = await db_session.get(Event, uuid.UUID(response.json()["event_id"]))
    assert stored.user_id == uuid.UUID(cookie)


async def test_one_users_events_are_not_written_under_another(client, movie, db_session):
    first, second = str(uuid.uuid4()), str(uuid.uuid4())

    client.cookies.set("wend_uid", first)
    await client.post(
        "/api/v1/events",
        json={"domain": "movie", "item_id": str(movie.item_id), "rating": "loved"},
    )
    client.cookies.set("wend_uid", second)
    await client.post(
        "/api/v1/events",
        json={"domain": "movie", "item_id": str(movie.item_id), "rating": "disliked"},
    )

    rows = (await db_session.scalars(select(Event).where(Event.user_id == uuid.UUID(first)))).all()
    assert len(rows) == 1
    assert rows[0].rating is Rating.LOVED
