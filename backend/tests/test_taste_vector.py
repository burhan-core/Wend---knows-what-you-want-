"""Slice 1E: the taste vector, and ADR-0010's seed decay.

ADR-0010 said its two constraints must be enforced by a test in the slice that
introduces them, in the manner tests/test_discipline.py established for ADR-0003.
The weighting constraint lands here. The changepoint seed-exclusion belongs to
Phase 2 and is still owed.
"""

import uuid

import pytest
import pytest_asyncio
from sqlalchemy import select

from app.db.vector_store import ItemPoint, VectorStore
from app.ingestion.seed_catalog import ingest_seed_catalog
from app.models import Event, Item, User
from app.models.enums import Domain, EventSource, Rating
from app.services.taste_vector import (
    RATING_WEIGHTS,
    SEED_HALF_LIFE_EVENTS,
    compute_taste_vector,
    seed_multiplier,
)


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class TestSeedMultiplier:
    """ADR-0010: alpha = k / (k + n_real), with k = 15."""

    def test_at_zero_real_events_the_seed_is_the_whole_vector(self):
        assert seed_multiplier(0) == 1.0

    def test_at_k_real_events_the_seed_contributes_half(self):
        assert seed_multiplier(SEED_HALF_LIFE_EVENTS) == pytest.approx(0.5)

    def test_by_a_hundred_real_events_the_seed_is_effectively_noise(self):
        assert seed_multiplier(100) < 0.15

    def test_it_decays_monotonically(self):
        values = [seed_multiplier(n) for n in range(0, 200, 7)]
        assert values == sorted(values, reverse=True)

    def test_it_never_reaches_zero(self):
        """A user who never logs anything again keeps the taste they declared."""
        assert seed_multiplier(10_000) > 0

    def test_a_negative_count_cannot_amplify_the_seed(self):
        assert seed_multiplier(-5) == 1.0


class TestRatingWeights:
    def test_loved_pulls_harder_than_liked(self):
        assert RATING_WEIGHTS[Rating.LOVED] > RATING_WEIGHTS[Rating.LIKED] > 0

    def test_neutral_is_exactly_zero(self):
        """Treating indifference as weak approval would let it accumulate into a
        preference over enough logs."""
        assert RATING_WEIGHTS[Rating.NEUTRAL] == 0.0

    def test_disliked_pushes_away(self):
        assert RATING_WEIGHTS[Rating.DISLIKED] < 0

    def test_a_dislike_constrains_less_than_a_love(self):
        """ "Not this" rules out far less than "this" does."""
        assert abs(RATING_WEIGHTS[Rating.DISLIKED]) < RATING_WEIGHTS[Rating.LOVED]

    def test_every_rating_has_a_weight(self):
        assert set(RATING_WEIGHTS) == set(Rating)


@pytest_asyncio.fixture
async def store():
    vector_store = VectorStore(collection=f"taste_test_{uuid.uuid4().hex[:12]}")
    await vector_store.ensure_collection()
    yield vector_store
    await vector_store.drop()


@pytest_asyncio.fixture
async def user(db_session):
    row = User()
    db_session.add(row)
    await db_session.flush()
    return row.user_id


def unit(index: int, dimension: int = 768) -> list[float]:
    """A basis vector, so similarity between fixtures is exactly known."""
    vector = [0.0] * dimension
    vector[index] = 1.0
    return vector


@pytest_asyncio.fixture
async def world(db_session, store):
    """Three items on orthogonal axes, plus their points in the store.

    Orthogonal on purpose: any similarity the tests observe comes from the
    weighting under test, never from the fixtures happening to resemble each other.
    """
    items = {}
    for index, (key, domain, title) in enumerate(
        [
            ("a", Domain.MOVIE, "Axis A"),
            ("b", Domain.MUSIC, "Axis B"),
            ("c", Domain.BOOK, "Axis C"),
        ]
    ):
        item = Item(domain=domain, title=title, external_id=f"axis:{key}")
        db_session.add(item)
        await db_session.flush()
        await store.upsert(
            [ItemPoint(item_id=item.item_id, domain=domain, title=title, vector=unit(index))]
        )
        items[key] = item
    return items


async def log(db_session, user, item, rating, source=EventSource.MANUAL):
    event = Event(
        user_id=user, domain=item.domain, item_id=item.item_id, rating=rating, source=source
    )
    db_session.add(event)
    await db_session.flush()
    return event


class TestComputeTasteVector:
    async def test_a_user_with_no_events_has_no_vector(self, db_session, user, store):
        assert await compute_taste_vector(db_session, user, store=store) is None

    async def test_one_loved_item_gives_that_item_s_direction(self, db_session, user, store, world):
        await log(db_session, user, world["a"], Rating.LOVED)
        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, unit(0)) == pytest.approx(1.0)

    async def test_the_vector_is_unit_length(self, db_session, user, store, world):
        """It is used as a direction for cosine retrieval, so magnitude carries no
        meaning - and normalizing keeps a user with 400 events comparable to one
        with 4."""
        await log(db_session, user, world["a"], Rating.LOVED)
        await log(db_session, user, world["b"], Rating.LIKED)
        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, taste.vector) == pytest.approx(1.0)

    async def test_a_loved_item_outweighs_a_liked_one(self, db_session, user, store, world):
        await log(db_session, user, world["a"], Rating.LOVED)
        await log(db_session, user, world["b"], Rating.LIKED)
        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, unit(0)) > cosine(taste.vector, unit(1))

    async def test_a_neutral_rating_moves_nothing(self, db_session, user, store, world):
        await log(db_session, user, world["a"], Rating.LOVED)
        before = (await compute_taste_vector(db_session, user, store=store)).vector

        await log(db_session, user, world["b"], Rating.NEUTRAL)
        after = (await compute_taste_vector(db_session, user, store=store)).vector
        assert cosine(before, after) == pytest.approx(1.0)

    async def test_a_dislike_moves_the_vector_away_from_the_item(
        self, db_session, user, store, world
    ):
        await log(db_session, user, world["a"], Rating.LOVED)
        await log(db_session, user, world["b"], Rating.DISLIKED)
        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, unit(1)) < 0

    async def test_a_user_whose_signals_exactly_cancel_has_no_vector(
        self, db_session, user, store, world
    ):
        """The zero vector would send ANN search off in whatever direction the
        index happened to favour, which is worse than admitting there is no signal."""
        await log(db_session, user, world["a"], Rating.LOVED)
        await log(db_session, user, world["a"], Rating.LOVED)
        # Two loves and five dislikes of the same item: 2*1.0 - 5*0.4 = 0.
        for _ in range(5):
            await log(db_session, user, world["a"], Rating.DISLIKED)
        assert await compute_taste_vector(db_session, user, store=store) is None

    async def test_a_user_who_rated_everything_neutral_has_no_vector(
        self, db_session, user, store, world
    ):
        await log(db_session, user, world["a"], Rating.NEUTRAL)
        await log(db_session, user, world["b"], Rating.NEUTRAL)
        assert await compute_taste_vector(db_session, user, store=store) is None

    async def test_an_unembedded_item_is_skipped_not_invented(self, db_session, user, store):
        """Inventing coordinates would move the vector somewhere the user never went."""
        item = Item(domain=Domain.MOVIE, title="Never embedded", external_id="ghost:1")
        db_session.add(item)
        await db_session.flush()
        await log(db_session, user, item, Rating.LOVED)

        assert await compute_taste_vector(db_session, user, store=store) is None

    async def test_one_users_events_do_not_move_another_users_vector(
        self, db_session, user, store, world
    ):
        other = User()
        db_session.add(other)
        await db_session.flush()

        await log(db_session, user, world["a"], Rating.LOVED)
        await log(db_session, other.user_id, world["b"], Rating.LOVED)

        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, unit(0)) == pytest.approx(1.0)

    async def test_the_domain_filter_restricts_which_events_contribute(
        self, db_session, user, store, world
    ):
        await log(db_session, user, world["a"], Rating.LOVED)  # movie
        await log(db_session, user, world["b"], Rating.LOVED)  # music

        movies_only = await compute_taste_vector(db_session, user, store=store, domain=Domain.MOVIE)
        assert cosine(movies_only.vector, unit(0)) == pytest.approx(1.0)

    async def test_it_reports_what_it_was_computed_from(self, db_session, user, store, world):
        await log(db_session, user, world["a"], Rating.LOVED)
        await log(db_session, user, world["b"], Rating.LOVED, source=EventSource.SEED)

        taste = await compute_taste_vector(db_session, user, store=store)
        assert taste.event_count == 2
        assert taste.real_event_count == 1
        assert taste.seed_multiplier == pytest.approx(seed_multiplier(1))


class TestSeedDecayInPractice:
    """ADR-0010's core claim: onboarding picks must not anchor a user forever."""

    async def test_a_seed_only_user_gets_their_seed_direction(self, db_session, user, store, world):
        await log(db_session, user, world["a"], Rating.LOVED, source=EventSource.SEED)
        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, unit(0)) == pytest.approx(1.0)
        assert taste.seed_multiplier == 1.0

    async def test_real_events_pull_the_vector_away_from_the_seed(
        self, db_session, user, store, world
    ):
        await log(db_session, user, world["a"], Rating.LOVED, source=EventSource.SEED)

        similarities = []
        for _ in range(20):
            await log(db_session, user, world["b"], Rating.LOVED)
            taste = await compute_taste_vector(db_session, user, store=store)
            similarities.append(cosine(taste.vector, unit(0)))

        assert similarities == sorted(similarities, reverse=True)
        assert similarities[-1] < 0.2, "twenty real logs must outvote one signup pick"

    async def test_the_aspirational_signup_problem(self, db_session, user, store, world):
        """The scenario ADR-0010 is written about: three Tarkovsky films at signup,
        then twenty comedies. The twenty are what the user actually told you."""
        for _ in range(3):
            await log(db_session, user, world["a"], Rating.LOVED, source=EventSource.SEED)
        for _ in range(20):
            await log(db_session, user, world["b"], Rating.LOVED)

        taste = await compute_taste_vector(db_session, user, store=store)
        assert cosine(taste.vector, unit(1)) > cosine(taste.vector, unit(0))

    async def test_without_the_decay_the_seed_would_still_dominate(
        self, db_session, user, store, world
    ):
        """Guards the decay itself: at equal weight, three seed loves beat two
        real ones, and this test is what fails if the multiplier is dropped."""
        for _ in range(3):
            await log(db_session, user, world["a"], Rating.LOVED, source=EventSource.SEED)
        for _ in range(2):
            await log(db_session, user, world["b"], Rating.LOVED)

        alpha = seed_multiplier(2)
        seeded = 3 * alpha * RATING_WEIGHTS[Rating.LOVED]
        real = 2 * RATING_WEIGHTS[Rating.LOVED]
        assert seeded < 3 * RATING_WEIGHTS[Rating.LOVED], "the multiplier must be applied"

        taste = await compute_taste_vector(db_session, user, store=store)
        expected = seeded / (seeded**2 + real**2) ** 0.5
        assert cosine(taste.vector, unit(0)) == pytest.approx(expected, abs=1e-6)


class TestAgainstTheRealCatalog:
    """One end-to-end pass over the bundled catalog, with a fake encoder standing
    in for the model: proves the pieces compose, not that the space is good."""

    async def test_a_user_who_loves_one_real_item_gets_a_usable_vector(
        self, db_session, user, store
    ):
        from app.jobs.backfill_embeddings import backfill_embeddings
        from tests.test_embeddings import FakeEncoder

        await ingest_seed_catalog(db_session)
        await backfill_embeddings(db_session, store=store, encoder=FakeEncoder())

        item = await db_session.scalar(select(Item).where(Item.domain == Domain.MUSIC).limit(1))
        await log(db_session, user, item, Rating.LOVED)

        taste = await compute_taste_vector(db_session, user, store=store)
        assert taste is not None
        assert len(taste.vector) == 768
        assert cosine(taste.vector, taste.vector) == pytest.approx(1.0)
