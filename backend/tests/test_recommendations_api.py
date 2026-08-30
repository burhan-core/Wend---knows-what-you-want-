"""Slice 1F: retrieval, ranking, the dashboard, and feedback.

The payoff slice - the first point at which a rated event changes what comes
back. Tests run against real Postgres and real Qdrant with a deterministic fake
encoder: the question here is whether the pipeline composes and the contract
holds, not whether the embedding space is any good (that is test_embeddings.py).
"""

import uuid

import pytest
import pytest_asyncio
from sqlalchemy import func, select

from app.db.vector_store import VectorStore
from app.ingestion.seed_catalog import ingest_seed_catalog
from app.jobs.backfill_embeddings import backfill_embeddings
from app.models import Event, Item, Recommendation
from app.models.enums import Domain, EventSource, MoodTag, Rating, RecFeedback
from app.services.mood import current_mood
from app.services.ranking import CosineRanker, renumber
from app.services.recommendations import COLD_START_VERSION
from tests.test_embeddings import FakeEncoder


@pytest_asyncio.fixture
async def store():
    vector_store = VectorStore(collection=f"recs_test_{uuid.uuid4().hex[:12]}")
    await vector_store.ensure_collection()
    yield vector_store
    await vector_store.drop()


@pytest_asyncio.fixture
async def world(db_session, store, monkeypatch):
    """The full bundled catalog, embedded, with the default VectorStore pointed
    at this test's throwaway collection so the routes need no injection seam."""
    import app.services.recommendations as recommendations_module
    import app.services.taste_vector as taste_module

    await ingest_seed_catalog(db_session)
    await backfill_embeddings(db_session, store=store, encoder=FakeEncoder())

    monkeypatch.setattr(recommendations_module, "VectorStore", lambda *a, **k: store)
    monkeypatch.setattr(taste_module, "VectorStore", lambda *a, **k: store)
    return store


@pytest_asyncio.fixture
async def cookie(client):
    """A fresh per-test identity, so one test's ratings never colour another's."""
    value = str(uuid.uuid4())
    client.cookies.set("wend_uid", value)
    return uuid.UUID(value)


async def rate(client, db_session, domain: Domain, title_like: str, rating: Rating, **extra):
    item = await db_session.scalar(
        select(Item).where(Item.domain == domain, Item.title.ilike(f"%{title_like}%")).limit(1)
    )
    assert item is not None, f"no {domain.value} matching {title_like!r}"
    response = await client.post(
        "/api/v1/events",
        json={
            "domain": domain.value,
            "item_id": str(item.item_id),
            "rating": rating.value,
            **extra,
        },
    )
    assert response.status_code == 201, response.text
    return item


class TestRanking:
    def test_the_untrained_ranker_says_it_is_untrained(self):
        """model_version must never let today's cosine ranking be mistaken later
        for one produced by the trained re-ranker."""
        assert "untrained" in CosineRanker().model_version

    def test_ranking_is_by_descending_score(self):
        from app.db.vector_store import SearchHit

        hits = [
            SearchHit(uuid.uuid4(), Domain.MOVIE, f"Item {n}", score=score)
            for n, score in enumerate([0.2, 0.9, 0.5])
        ]
        ranked = CosineRanker().rank(hits)
        assert [item.score for item in ranked] == [0.9, 0.5, 0.2]
        assert [item.rank for item in ranked] == [1, 2, 3]

    def test_renumbering_restates_rank_as_position(self):
        """rank becomes training data; position bias is only interpretable if the
        number is the position the user actually saw."""
        from app.db.vector_store import SearchHit
        from app.services.ranking import RankedItem

        items = [
            RankedItem(SearchHit(uuid.uuid4(), Domain.MOVIE, "x", 0.5), score=0.5, rank=7),
            RankedItem(SearchHit(uuid.uuid4(), Domain.MOVIE, "y", 0.4), score=0.4, rank=9),
        ]
        assert [item.rank for item in renumber(items)] == [1, 2]


class TestRecommendationsEndpoint:
    async def test_a_cold_account_still_gets_a_rail(self, client, world, cookie):
        """An empty rail is a worse first impression than an unpersonalized one."""
        response = await client.get("/api/v1/recommendations", params={"domain": "movie"})
        assert response.status_code == 200
        body = response.json()
        assert body["items"]

    async def test_a_cold_account_does_not_claim_to_be_ranked(self, client, world, cookie):
        body = (await client.get("/api/v1/recommendations", params={"domain": "movie"})).json()
        assert body["model_version"] == COLD_START_VERSION

    async def test_a_user_with_taste_is_ranked_by_the_ranker(
        self, client, db_session, world, cookie
    ):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        body = (await client.get("/api/v1/recommendations", params={"domain": "movie"})).json()
        assert body["model_version"] == CosineRanker().model_version

    async def test_the_response_matches_the_documented_shape(
        self, client, db_session, world, cookie
    ):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        body = (await client.get("/api/v1/recommendations", params={"domain": "movie"})).json()
        assert set(body) == {"domain", "model_version", "items"}
        assert set(body["items"][0]) == {"rec_id", "item_id", "title", "score", "rank", "why"}

    async def test_ranks_are_one_based_and_contiguous(self, client, db_session, world, cookie):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 5})
        ).json()["items"]
        assert [item["rank"] for item in items] == [1, 2, 3, 4, 5]

    async def test_it_does_not_recommend_something_already_rated(
        self, client, db_session, world, cookie
    ):
        rated = await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 50})
        ).json()["items"]
        assert str(rated.item_id) not in {item["item_id"] for item in items}

    async def test_it_stays_inside_the_requested_domain(self, client, db_session, world, cookie):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "book", "limit": 10})
        ).json()["items"]

        titles = {item["title"] for item in items}
        books = set(await db_session.scalars(select(Item.title).where(Item.domain == Domain.BOOK)))
        assert titles <= books

    async def test_limit_is_honoured(self, client, db_session, world, cookie):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 3})
        ).json()["items"]
        assert len(items) == 3

    async def test_an_unknown_domain_is_422(self, client, world, cookie):
        response = await client.get("/api/v1/recommendations", params={"domain": "podcast"})
        assert response.status_code == 422

    async def test_a_limit_over_the_maximum_is_422(self, client, world, cookie):
        response = await client.get(
            "/api/v1/recommendations", params={"domain": "movie", "limit": 500}
        )
        assert response.status_code == 422

    async def test_domain_is_required(self, client, world, cookie):
        assert (await client.get("/api/v1/recommendations")).status_code == 422


class TestServedRecommendationsAreLogged:
    """docs/DATA_MODEL.md: a recommendation never recorded as shown cannot teach
    anything, and the Phase 3 bandit learns from exactly these rows."""

    async def test_every_served_item_is_written_to_the_table(
        self, client, db_session, world, cookie
    ):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        before = await db_session.scalar(select(func.count()).select_from(Recommendation))

        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 6})
        ).json()["items"]
        after = await db_session.scalar(select(func.count()).select_from(Recommendation))
        assert after - before == len(items) == 6

    async def test_the_logged_row_carries_the_rank_that_was_shown(
        self, client, db_session, world, cookie
    ):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 4})
        ).json()["items"]

        for item in items:
            row = await db_session.get(Recommendation, uuid.UUID(item["rec_id"]))
            assert row.rank == item["rank"]
            assert row.score == pytest.approx(item["score"])

    async def test_a_served_row_starts_with_no_feedback(self, client, db_session, world, cookie):
        """Null means shown but not yet acted on - not the same as a skip."""
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 2})
        ).json()["items"]
        row = await db_session.get(Recommendation, uuid.UUID(items[0]["rec_id"]))
        assert row.feedback is None

    async def test_the_row_is_attributed_to_the_cookie_user(
        self, client, db_session, world, cookie
    ):
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 1})
        ).json()["items"]
        row = await db_session.get(Recommendation, uuid.UUID(items[0]["rec_id"]))
        assert row.user_id == cookie


class TestFeedback:
    async def _serve_one(self, client):
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 1})
        ).json()["items"]
        return items[0]["rec_id"]

    async def test_feedback_is_recorded(self, client, db_session, world, cookie):
        rec_id = await self._serve_one(client)
        response = await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "like"}
        )
        assert response.status_code == 200
        assert response.json() == {"rec_id": rec_id, "feedback": "like"}

        row = await db_session.get(Recommendation, uuid.UUID(rec_id))
        assert row.feedback is RecFeedback.LIKE

    @pytest.mark.parametrize("value", ["like", "dislike", "skip"])
    async def test_every_feedback_value_is_accepted(self, client, world, cookie, value):
        rec_id = await self._serve_one(client)
        response = await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": value}
        )
        assert response.status_code == 200

    async def test_an_unknown_feedback_value_is_422(self, client, world, cookie):
        rec_id = await self._serve_one(client)
        response = await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "shrug"}
        )
        assert response.status_code == 422

    async def test_an_unknown_rec_id_is_404(self, client, world, cookie):
        response = await client.post(
            f"/api/v1/recommendations/{uuid.uuid4()}/feedback", json={"feedback": "like"}
        )
        assert response.status_code == 404

    async def test_feedback_twice_is_409(self, client, world, cookie):
        """A second reward for one impression would double-count in the bandit."""
        rec_id = await self._serve_one(client)
        await client.post(f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "like"})
        second = await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "dislike"}
        )
        assert second.status_code == 409

    async def test_the_first_feedback_survives_a_rejected_second(
        self, client, db_session, world, cookie
    ):
        rec_id = await self._serve_one(client)
        await client.post(f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "like"})
        await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "dislike"}
        )
        row = await db_session.get(Recommendation, uuid.UUID(rec_id))
        assert row.feedback is RecFeedback.LIKE

    async def test_another_users_rec_id_is_404_not_403(self, client, world, cookie):
        """Indistinguishable from an unknown id on purpose, so the endpoint is
        never an oracle for which rec_ids exist."""
        rec_id = await self._serve_one(client)
        client.cookies.set("wend_uid", str(uuid.uuid4()))
        response = await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "like"}
        )
        assert response.status_code == 404


class TestWhy:
    """ADR-0006: the LLM phrases the explanation, it does not decide it. The
    substance is a fact the system already knows, so the card is explainable
    with no API key configured."""

    async def test_a_cold_account_has_no_why(self, client, world, cookie):
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 1})
        ).json()["items"]
        assert items[0]["why"] is None

    async def test_the_why_names_something_the_user_actually_rated(
        self, client, db_session, world, cookie
    ):
        loved = await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 3})
        ).json()["items"]
        assert all(loved.title in item["why"] for item in items)
        assert all(item["why"].startswith("Because you loved") for item in items)

    async def test_a_liked_item_is_described_as_liked(self, client, db_session, world, cookie):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LIKED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 1})
        ).json()["items"]
        assert items[0]["why"].startswith("Because you liked")

    async def test_a_cross_domain_reason_says_so(self, client, db_session, world, cookie):
        """The cross-domain case is the product, so it is said out loud."""
        await rate(client, db_session, Domain.MUSIC, "Kid A", Rating.LOVED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 1})
        ).json()["items"]
        assert "a music with a similar feel" in items[0]["why"]

    async def test_a_dislike_is_never_offered_as_a_reason(self, client, db_session, world, cookie):
        disliked = await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.DISLIKED)
        items = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 5})
        ).json()["items"]
        assert all(item["why"] is None or disliked.title not in item["why"] for item in items)


class TestMood:
    async def test_a_cold_account_has_no_dominant_mood(self, db_session, cookie):
        """The client falls back to the neutral gray-blue palette."""
        mood = await current_mood(db_session, cookie)
        assert mood.dominant is None
        assert mood.sampled_events == 0

    async def test_the_modal_mood_wins(self, client, db_session, world, cookie):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, mood_tag="calm")
        await rate(client, db_session, Domain.MOVIE, "Arrival", Rating.LOVED, mood_tag="calm")
        await rate(client, db_session, Domain.MOVIE, "The Raid", Rating.LOVED, mood_tag="energetic")

        mood = await current_mood(db_session, cookie)
        assert mood.dominant is MoodTag.CALM
        assert mood.confidence == pytest.approx(2 / 3)
        assert mood.sampled_events == 3

    async def test_skipped_check_ins_are_excluded_not_imputed(
        self, client, db_session, world, cookie
    ):
        """Skipping is a legitimate outcome, not missing data."""
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, mood_tag="calm")
        await rate(client, db_session, Domain.MOVIE, "Arrival", Rating.LOVED)

        mood = await current_mood(db_session, cookie)
        assert mood.sampled_events == 1
        assert mood.confidence == 1.0

    async def test_a_tie_resolves_deterministically(self, client, db_session, world, cookie):
        """Otherwise the background colour flickers between two equally-common
        moods across otherwise identical requests."""
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, mood_tag="calm")
        await rate(client, db_session, Domain.MOVIE, "Arrival", Rating.LOVED, mood_tag="cozy")

        first = await current_mood(db_session, cookie)
        second = await current_mood(db_session, cookie)
        assert first.dominant is second.dominant

    async def test_one_users_mood_does_not_leak_into_anothers(
        self, client, db_session, world, cookie
    ):
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, mood_tag="calm")
        other = await current_mood(db_session, uuid.uuid4())
        assert other.dominant is None


class TestDashboard:
    async def test_it_returns_the_documented_shape(self, client, world, cookie):
        response = await client.get("/api/v1/dashboard")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"mood_state", "rails", "drift"}
        assert set(body["mood_state"]) == {"dominant", "confidence", "sampled_events"}
        assert set(body["drift"]) == {
            "changepoint_detected",
            "last_changepoint_at",
            "active_cluster",
        }

    async def test_every_domain_gets_a_rail(self, client, world, cookie):
        body = (await client.get("/api/v1/dashboard")).json()
        assert {rail["domain"] for rail in body["rails"]} == {d.value for d in Domain}

    async def test_rail_items_carry_what_the_card_renders(self, client, world, cookie):
        body = (await client.get("/api/v1/dashboard")).json()
        item = body["rails"][0]["items"][0]
        assert set(item) == {"item_id", "title", "why", "image_url", "rec_id"}

    async def test_drift_is_inert_until_phase_two(self, client, world, cookie):
        """Reported as inert rather than omitted, so the client renders the panel
        now and the values start moving later."""
        drift = (await client.get("/api/v1/dashboard")).json()["drift"]
        assert drift == {
            "changepoint_detected": False,
            "last_changepoint_at": None,
            "active_cluster": 0,
        }

    async def test_the_mood_colour_reflects_recent_check_ins(
        self, client, db_session, world, cookie
    ):
        await rate(
            client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, mood_tag="melancholic"
        )
        body = (await client.get("/api/v1/dashboard")).json()
        assert body["mood_state"]["dominant"] == "melancholic"

    async def test_dashboard_rails_are_logged_as_recommendations(
        self, client, db_session, world, cookie
    ):
        before = await db_session.scalar(select(func.count()).select_from(Recommendation))
        body = (await client.get("/api/v1/dashboard")).json()
        served = sum(len(rail["items"]) for rail in body["rails"])
        after = await db_session.scalar(select(func.count()).select_from(Recommendation))
        assert after - before == served


class TestTasteActuallyChangesTheRails:
    """The claim the whole product rests on, end to end through HTTP."""

    async def test_rating_something_changes_what_comes_back(
        self, client, db_session, world, cookie
    ):
        before = [
            item["item_id"]
            for item in (
                await client.get("/api/v1/recommendations", params={"domain": "book", "limit": 5})
            ).json()["items"]
        ]
        await rate(client, db_session, Domain.MUSIC, "Kid A", Rating.LOVED)
        after = [
            item["item_id"]
            for item in (
                await client.get("/api/v1/recommendations", params={"domain": "book", "limit": 5})
            ).json()["items"]
        ]
        assert before != after, "a rating in one domain must move another domain's rail"

    async def test_seed_events_still_produce_recommendations(
        self, client, db_session, world, cookie
    ):
        """ADR-0010: onboarding picks go through POST /events with source=seed,
        which is why seeding needs no endpoint of its own."""
        await rate(
            client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, source=EventSource.SEED.value
        )
        body = (
            await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 3})
        ).json()
        assert body["model_version"] == CosineRanker().model_version
        assert len(body["items"]) == 3

    async def test_two_users_with_opposite_taste_get_different_rails(
        self, client, db_session, world
    ):
        first, second = str(uuid.uuid4()), str(uuid.uuid4())

        client.cookies.set("wend_uid", first)
        await rate(client, db_session, Domain.MUSIC, "Music for Airports", Rating.LOVED)
        first_rail = [
            item["item_id"]
            for item in (
                await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 5})
            ).json()["items"]
        ]

        client.cookies.set("wend_uid", second)
        await rate(client, db_session, Domain.MUSIC, "To Pimp a Butterfly", Rating.LOVED)
        second_rail = [
            item["item_id"]
            for item in (
                await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 5})
            ).json()["items"]
        ]

        assert first_rail != second_rail

    async def test_the_whole_loop_runs(self, client, db_session, world, cookie):
        """log an event, get a rail, give feedback - the full round trip."""
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED, mood_tag="calm")

        dashboard = (await client.get("/api/v1/dashboard")).json()
        assert dashboard["mood_state"]["dominant"] == "calm"

        rec_id = dashboard["rails"][0]["items"][0]["rec_id"]
        feedback = await client.post(
            f"/api/v1/recommendations/{rec_id}/feedback", json={"feedback": "like"}
        )
        assert feedback.status_code == 200

        row = await db_session.get(Recommendation, uuid.UUID(rec_id))
        assert row.feedback is RecFeedback.LIKE
        assert row.user_id == cookie

    async def test_events_and_recommendations_agree_on_the_user(
        self, client, db_session, world, cookie
    ):
        """ADR-0003: every behavioural table carries user_id as a real foreign key."""
        await rate(client, db_session, Domain.MOVIE, "Solaris", Rating.LOVED)
        await client.get("/api/v1/recommendations", params={"domain": "movie", "limit": 2})

        event_users = set(
            await db_session.scalars(select(Event.user_id).where(Event.user_id == cookie))
        )
        rec_users = set(
            await db_session.scalars(
                select(Recommendation.user_id).where(Recommendation.user_id == cookie)
            )
        )
        assert event_users == rec_users == {cookie}
