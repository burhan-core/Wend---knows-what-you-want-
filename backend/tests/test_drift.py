"""Phase 2 end to end: the drift panel, taste modes, and the ADR-0010 debt.

ADR-0010 named two constraints and said each must get an enforcement test in the
slice that introduces it. The weighting one landed in slice 1E. This file pays
the second: the changepoint detector must never see seed events.
"""

import uuid

import numpy as np
import pytest_asyncio
from sqlalchemy import select

from app.db.vector_store import ItemPoint, VectorStore
from app.models import Event, Item, User
from app.models.enums import Domain, EventSource, Rating
from app.services.clusters import (
    MIN_EVENTS_FOR_CLUSTERING,
    active_cluster,
    fit_taste_modes,
    store_taste_modes,
)
from app.services.drift import compute_drift


@pytest_asyncio.fixture
async def store():
    vector_store = VectorStore(collection=f"drift_test_{uuid.uuid4().hex[:12]}")
    await vector_store.ensure_collection()
    yield vector_store
    await vector_store.drop()


@pytest_asyncio.fixture
async def user(db_session):
    row = User()
    db_session.add(row)
    await db_session.flush()
    return row.user_id


async def add_item(db_session, store, domain: Domain, title: str, vector: list[float]) -> Item:
    item = Item(domain=domain, title=title, external_id=f"drift:{uuid.uuid4().hex[:10]}")
    db_session.add(item)
    await db_session.flush()
    await store.upsert([ItemPoint(item_id=item.item_id, domain=domain, title=title, vector=vector)])
    return item


def direction(index: int, jitter: float, rng, dims: int = 768) -> list[float]:
    """A unit-ish vector clustered around axis `index`."""
    vector = rng.normal(scale=jitter, size=dims)
    vector[index] += 1.0
    return (vector / np.linalg.norm(vector)).tolist()


async def log_run(db_session, store, user, axis: int, count: int, rng, source=EventSource.MANUAL):
    """`count` loved events all pointing the same way in the space."""
    items = []
    for n in range(count):
        item = await add_item(
            db_session,
            store,
            Domain.MOVIE,
            f"Axis{axis} #{n} {uuid.uuid4().hex[:6]}",
            direction(axis, 0.08, rng),
        )
        db_session.add(
            Event(
                user_id=user,
                domain=Domain.MOVIE,
                item_id=item.item_id,
                rating=Rating.LOVED,
                source=source,
            )
        )
        items.append(item)
    await db_session.flush()
    return items


class TestClusters:
    def test_too_few_events_is_not_clustered(self):
        rng = np.random.default_rng(1)
        assert fit_taste_modes(rng.normal(size=(MIN_EVENTS_FOR_CLUSTERING - 1, 4))) is None

    def test_one_genuine_mode_is_reported_as_no_modes(self):
        """Reporting "you have three modes" about a user who has one is a
        confident lie."""
        rng = np.random.default_rng(2)
        assert fit_taste_modes(rng.normal(size=(60, 4))) is None

    def test_two_separated_groups_are_found(self):
        rng = np.random.default_rng(3)
        blob = np.vstack(
            [
                rng.normal(loc=0.0, scale=0.3, size=(30, 4)),
                rng.normal(loc=8.0, scale=0.3, size=(30, 4)),
            ]
        )
        modes = fit_taste_modes(blob)
        assert modes is not None
        assert modes.count == 2

    def test_it_never_proposes_more_than_four_modes(self):
        """Past four, a user cannot recognise themselves in the split."""
        rng = np.random.default_rng(4)
        blob = np.vstack([rng.normal(loc=10.0 * k, scale=0.2, size=(20, 4)) for k in range(7)])
        modes = fit_taste_modes(blob)
        assert modes is not None
        assert modes.count <= 4

    def test_clustering_is_deterministic(self):
        """The drift panel must not tell a different story on two page loads."""
        rng = np.random.default_rng(5)
        blob = np.vstack(
            [
                rng.normal(loc=0.0, scale=0.3, size=(30, 4)),
                rng.normal(loc=8.0, scale=0.3, size=(30, 4)),
            ]
        )
        assert fit_taste_modes(blob).centroids == fit_taste_modes(blob).centroids

    def test_active_cluster_is_zero_when_there_are_no_modes(self):
        assert active_cluster(None, np.zeros((3, 4))) == 0

    def test_active_cluster_follows_recent_activity(self):
        rng = np.random.default_rng(6)
        low = rng.normal(loc=0.0, scale=0.3, size=(30, 4))
        high = rng.normal(loc=8.0, scale=0.3, size=(30, 4))
        modes = fit_taste_modes(np.vstack([low, high]))

        near_low = active_cluster(modes, low[:5])
        near_high = active_cluster(modes, high[:5])
        assert near_low != near_high

    async def test_centroids_persist_on_the_user_row(self, db_session, user):
        rng = np.random.default_rng(7)
        modes = fit_taste_modes(
            np.vstack(
                [
                    rng.normal(loc=0.0, scale=0.3, size=(30, 4)),
                    rng.normal(loc=8.0, scale=0.3, size=(30, 4)),
                ]
            )
        )
        await store_taste_modes(db_session, user, modes)
        row = await db_session.get(User, user)
        assert row.taste_cluster_centroids["k"] == modes.count

    async def test_no_modes_is_stored_as_null(self, db_session, user):
        """Null means "one mode", which is the Phase 1 taste vector, and that is
        the same thing the client should do for "not computed yet"."""
        await store_taste_modes(db_session, user, None)
        row = await db_session.get(User, user)
        assert row.taste_cluster_centroids is None


class TestDrift:
    async def test_a_user_with_no_events_gets_an_empty_trajectory(self, db_session, user, store):
        """Empty points rather than an error - a new account is a normal state."""
        drift = await compute_drift(db_session, user, store=store)
        assert drift.points == []
        assert drift.changepoints == []
        assert drift.active_cluster == 0

    async def test_every_usable_event_becomes_a_point(self, db_session, user, store):
        rng = np.random.default_rng(10)
        await log_run(db_session, store, user, axis=0, count=12, rng=rng)
        drift = await compute_drift(db_session, user, store=store)
        assert len(drift.points) == 12

    async def test_points_are_two_dimensional_and_finite(self, db_session, user, store):
        rng = np.random.default_rng(11)
        await log_run(db_session, store, user, axis=0, count=15, rng=rng)
        drift = await compute_drift(db_session, user, store=store)
        assert all(np.isfinite([point.x, point.y]).all() for point in drift.points)

    async def test_points_are_in_time_order(self, db_session, user, store):
        rng = np.random.default_rng(12)
        await log_run(db_session, store, user, axis=0, count=12, rng=rng)
        drift = await compute_drift(db_session, user, store=store)
        assert [p.t for p in drift.points] == sorted(p.t for p in drift.points)

    async def test_a_neutral_rating_contributes_no_point(self, db_session, user, store):
        rng = np.random.default_rng(13)
        await log_run(db_session, store, user, axis=0, count=10, rng=rng)
        item = await add_item(db_session, store, Domain.MOVIE, "Meh", direction(3, 0.1, rng))
        db_session.add(
            Event(
                user_id=user,
                domain=Domain.MOVIE,
                item_id=item.item_id,
                rating=Rating.NEUTRAL,
            )
        )
        await db_session.flush()

        drift = await compute_drift(db_session, user, store=store)
        assert len(drift.points) == 10

    async def test_an_unembedded_item_contributes_no_point(self, db_session, user, store):
        rng = np.random.default_rng(14)
        await log_run(db_session, store, user, axis=0, count=10, rng=rng)
        ghost = Item(domain=Domain.MOVIE, title="Ghost", external_id="ghost:drift")
        db_session.add(ghost)
        await db_session.flush()
        db_session.add(
            Event(user_id=user, domain=Domain.MOVIE, item_id=ghost.item_id, rating=Rating.LOVED)
        )
        await db_session.flush()

        drift = await compute_drift(db_session, user, store=store)
        assert len(drift.points) == 10

    async def test_a_steady_user_has_no_changepoint(self, db_session, user, store):
        """The false-positive case, which matters more than the true-positive one:
        telling someone they have changed when they have not is the failure that
        makes the whole panel untrustworthy."""
        rng = np.random.default_rng(15)
        await log_run(db_session, store, user, axis=0, count=60, rng=rng)
        drift = await compute_drift(db_session, user, store=store)
        assert drift.changepoints == []
        assert drift.detected is False

    async def test_a_genuine_shift_is_detected(self, db_session, user, store):
        rng = np.random.default_rng(16)
        await log_run(db_session, store, user, axis=0, count=30, rng=rng)
        await log_run(db_session, store, user, axis=1, count=30, rng=rng)

        drift = await compute_drift(db_session, user, store=store)
        assert drift.detected is True
        assert len(drift.changepoints) == 1

    async def test_the_changepoint_is_marked_on_the_trajectory(self, db_session, user, store):
        rng = np.random.default_rng(17)
        await log_run(db_session, store, user, axis=0, count=30, rng=rng)
        await log_run(db_session, store, user, axis=1, count=30, rng=rng)

        drift = await compute_drift(db_session, user, store=store)
        flagged = [index for index, p in enumerate(drift.points) if p.is_changepoint]
        assert len(flagged) == 1
        assert abs(flagged[0] - 30) <= 6

    async def test_the_changepoint_carries_a_time_and_a_summary(self, db_session, user, store):
        rng = np.random.default_rng(18)
        await log_run(db_session, store, user, axis=0, count=30, rng=rng)
        await log_run(db_session, store, user, axis=1, count=30, rng=rng)

        (changepoint,) = (await compute_drift(db_session, user, store=store)).changepoints
        assert changepoint.t is not None
        assert 0.0 <= changepoint.probability <= 1.0
        assert changepoint.summary.strip()

    async def test_the_summary_names_a_real_item(self, db_session, user, store):
        """Derived, not generated (ADR-0006) - so it is true with no API key."""
        rng = np.random.default_rng(19)
        await log_run(db_session, store, user, axis=0, count=30, rng=rng)
        await log_run(db_session, store, user, axis=1, count=30, rng=rng)

        (changepoint,) = (await compute_drift(db_session, user, store=store)).changepoints
        titles = set(await db_session.scalars(select(Item.title)))
        assert any(title in changepoint.summary for title in titles)

    async def test_last_changepoint_at_is_the_most_recent_one(self, db_session, user, store):
        rng = np.random.default_rng(20)
        await log_run(db_session, store, user, axis=0, count=25, rng=rng)
        await log_run(db_session, store, user, axis=1, count=25, rng=rng)
        await log_run(db_session, store, user, axis=2, count=25, rng=rng)

        drift = await compute_drift(db_session, user, store=store)
        assert drift.last_changepoint_at == drift.changepoints[-1].t

    async def test_one_users_history_does_not_appear_in_anothers_drift(
        self, db_session, user, store
    ):
        rng = np.random.default_rng(21)
        await log_run(db_session, store, user, axis=0, count=20, rng=rng)
        other = User()
        db_session.add(other)
        await db_session.flush()

        assert (await compute_drift(db_session, other.user_id, store=store)).points == []


class TestSeedExclusion:
    """ADR-0010's second constraint, owed since slice 1A.

    "Phase 2 filters source = 'seed' out of the taste-vector time series
    entirely." Seed events all land at t=0, and to BOCPD that burst is the
    largest discontinuity in the series - an artifact of the signup form,
    presented to the user as a discovery about their taste. Worse, it would fire
    on every account on day one, making the drift panel's first impression a
    false positive.
    """

    async def test_seed_events_are_not_points_on_the_trajectory(self, db_session, user, store):
        rng = np.random.default_rng(30)
        await log_run(db_session, store, user, axis=0, count=8, rng=rng, source=EventSource.SEED)
        await log_run(db_session, store, user, axis=0, count=12, rng=rng)

        drift = await compute_drift(db_session, user, store=store)
        assert len(drift.points) == 12, "seed events must not appear in the series"

    async def test_the_signup_burst_does_not_fire_a_changepoint(self, db_session, user, store):
        """The exact failure ADR-0010 predicts: onboarding picks pointing one way,
        then real behaviour pointing another, would look like a changepoint at
        event zero on every account."""
        rng = np.random.default_rng(31)
        await log_run(db_session, store, user, axis=0, count=10, rng=rng, source=EventSource.SEED)
        await log_run(db_session, store, user, axis=1, count=40, rng=rng)

        drift = await compute_drift(db_session, user, store=store)
        assert drift.changepoints == [], "the signup burst was treated as a taste change"

    async def test_a_seed_only_user_has_an_empty_trajectory(self, db_session, user, store):
        rng = np.random.default_rng(32)
        await log_run(db_session, store, user, axis=0, count=20, rng=rng, source=EventSource.SEED)
        assert (await compute_drift(db_session, user, store=store)).points == []

    async def test_a_real_shift_is_still_detected_alongside_seeds(self, db_session, user, store):
        """Excluding seeds must not cost sensitivity to genuine change."""
        rng = np.random.default_rng(33)
        await log_run(db_session, store, user, axis=3, count=10, rng=rng, source=EventSource.SEED)
        await log_run(db_session, store, user, axis=0, count=30, rng=rng)
        await log_run(db_session, store, user, axis=1, count=30, rng=rng)

        assert (await compute_drift(db_session, user, store=store)).detected is True


class TestDriftEndpoint:
    @pytest_asyncio.fixture
    async def wired(self, store, monkeypatch):
        import app.api.routes.dashboard as dashboard_module
        import app.services.drift as drift_module

        monkeypatch.setattr(drift_module, "VectorStore", lambda *a, **k: store)
        monkeypatch.setattr(dashboard_module, "compute_drift", drift_module.compute_drift)
        return store

    async def test_a_cold_account_gets_an_empty_trajectory(self, client, wired):
        client.cookies.set("wend_uid", str(uuid.uuid4()))
        response = await client.get("/api/v1/taste/drift")
        assert response.status_code == 200
        body = response.json()
        assert body["projection"] == "pca"
        assert body["points"] == []
        assert body["changepoints"] == []

    async def test_the_response_matches_the_documented_shape(
        self, client, db_session, wired, store
    ):
        user_id = uuid.uuid4()
        client.cookies.set("wend_uid", str(user_id))
        db_session.add(User(user_id=user_id))
        await db_session.flush()

        rng = np.random.default_rng(40)
        await log_run(db_session, store, user_id, axis=0, count=25, rng=rng)
        await log_run(db_session, store, user_id, axis=1, count=25, rng=rng)

        body = (await client.get("/api/v1/taste/drift")).json()
        assert set(body) == {"projection", "points", "changepoints"}
        assert set(body["points"][0]) == {"t", "x", "y", "is_changepoint"}
        assert set(body["changepoints"][0]) == {"t", "probability", "summary"}

    async def test_the_dashboard_drift_panel_is_no_longer_inert(
        self, client, db_session, wired, store
    ):
        user_id = uuid.uuid4()
        client.cookies.set("wend_uid", str(user_id))
        db_session.add(User(user_id=user_id))
        await db_session.flush()

        rng = np.random.default_rng(41)
        await log_run(db_session, store, user_id, axis=0, count=25, rng=rng)
        await log_run(db_session, store, user_id, axis=1, count=25, rng=rng)

        drift = (await client.get("/api/v1/dashboard")).json()["drift"]
        assert drift["changepoint_detected"] is True
        assert drift["last_changepoint_at"] is not None

    async def test_the_dashboard_still_reports_a_steady_user_as_steady(
        self, client, db_session, wired, store
    ):
        user_id = uuid.uuid4()
        client.cookies.set("wend_uid", str(user_id))
        db_session.add(User(user_id=user_id))
        await db_session.flush()

        rng = np.random.default_rng(42)
        await log_run(db_session, store, user_id, axis=0, count=40, rng=rng)

        drift = (await client.get("/api/v1/dashboard")).json()["drift"]
        assert drift["changepoint_detected"] is False
        assert drift["last_changepoint_at"] is None
