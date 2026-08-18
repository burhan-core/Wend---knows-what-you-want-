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
    a_response = await identity_client.get("/probe", cookies={COOKIE_NAME: str(uuid.uuid4())})
    b_response = await identity_client.get("/probe", cookies={COOKIE_NAME: str(uuid.uuid4())})
    a = uuid.UUID(a_response.json()["user_id"])
    b = uuid.UUID(b_response.json()["user_id"])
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
