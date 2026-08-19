"""Slice 1D: the shared embedding space, the vector store, and the backfill.

Tests run against real Qdrant for the same reason they run against real Postgres
(ADR-0012): the payload filter, the distance metric and the id semantics are
exactly what an in-memory fake would get wrong, and they are the parts that
matter.

The pipeline tests use a deterministic fake encoder so they stay fast. The real
model is exercised separately in TestTheSharedSpaceIsReal, which is the claim
ADR-0004 makes and therefore the one thing a fake cannot verify.
"""

import uuid

import pytest
import pytest_asyncio
from sqlalchemy import select

from app.db.vector_store import ItemPoint, VectorStore
from app.ingestion.catalog import CatalogRecord, embedding_text
from app.ingestion.seed_catalog import ingest_seed_catalog
from app.jobs.backfill_embeddings import backfill_embeddings, item_embedding_text
from app.models import Item
from app.models.enums import Domain
from app.services.embedding import EMBEDDING_DIM, get_encoder

SEED_CATALOG_SIZE = 69


class FakeEncoder:
    """Deterministic, dependency-free, and correctly shaped.

    Maps each text to a fixed vector, so identical text embeds identically -
    which is what the staleness logic depends on - without loading 420MB.
    """

    dimension = EMBEDDING_DIM

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            # zlib.crc32 rather than hash(): PYTHONHASHSEED randomizes str
            # hashing per process, and a test that depends on it fails roughly
            # never and then in CI only.
            import zlib

            seed = zlib.crc32(text.encode("utf-8"))
            raw = [
                ((seed >> (index % 24)) % 977 + index % 13) / 1000.0
                for index in range(self.dimension)
            ]
            norm = sum(value * value for value in raw) ** 0.5 or 1.0
            vectors.append([value / norm for value in raw])
        return vectors


@pytest_asyncio.fixture
async def store():
    """A throwaway collection per test, so tests never see each other's points."""
    vector_store = VectorStore(collection=f"items_test_{uuid.uuid4().hex[:12]}")
    await vector_store.ensure_collection()
    yield vector_store
    await vector_store.drop()


@pytest.fixture
def encoder():
    return FakeEncoder()


def point(title: str, domain: Domain, encoder: FakeEncoder, item_id=None) -> ItemPoint:
    (vector,) = encoder.encode([title])
    return ItemPoint(item_id=item_id or uuid.uuid4(), domain=domain, title=title, vector=vector)


class TestVectorStore:
    async def test_ensure_collection_is_idempotent(self, store):
        await store.ensure_collection()
        await store.ensure_collection()
        assert await store.count() == 0

    async def test_upserting_and_searching_round_trips(self, store, encoder):
        original = point("Solaris", Domain.MOVIE, encoder)
        assert await store.upsert([original]) == 1

        (hit,) = await store.search(original.vector, limit=1)
        assert hit.item_id == original.item_id
        assert hit.title == "Solaris"
        assert hit.domain is Domain.MOVIE

    async def test_an_exact_match_scores_essentially_one(self, store, encoder):
        """Cosine distance and normalized vectors have to agree, or every score
        downstream is subtly wrong while nothing visibly fails."""
        original = point("Solaris", Domain.MOVIE, encoder)
        await store.upsert([original])
        (hit,) = await store.search(original.vector, limit=1)
        assert hit.score == pytest.approx(1.0, abs=1e-4)

    async def test_the_point_id_is_the_item_id(self, store, encoder):
        """A separate point id would need a mapping table that can drift."""
        original = point("Solaris", Domain.MOVIE, encoder)
        await store.upsert([original])
        (hit,) = await store.search(original.vector, limit=1)
        assert hit.item_id == original.item_id

    async def test_upserting_the_same_item_twice_does_not_duplicate_it(self, store, encoder):
        item_id = uuid.uuid4()
        await store.upsert([point("Solaris", Domain.MOVIE, encoder, item_id)])
        await store.upsert([point("Solaris (1972)", Domain.MOVIE, encoder, item_id)])
        assert await store.count() == 1

    async def test_the_domain_filter_excludes_other_domains(self, store, encoder):
        movie = point("Solaris", Domain.MOVIE, encoder)
        book = point("Solaris", Domain.BOOK, encoder)
        await store.upsert([movie, book])

        hits = await store.search(movie.vector, domain=Domain.BOOK, limit=10)
        assert [hit.item_id for hit in hits] == [book.item_id]

    async def test_search_without_a_domain_spans_every_domain(self, store, encoder):
        """The cross-domain case is the product; it must not need a special path."""
        points = [point(f"Item {n}", domain, encoder) for n, domain in enumerate(Domain)]
        await store.upsert(points)
        hits = await store.search(points[0].vector, limit=10)
        assert {hit.domain for hit in hits} == set(Domain)

    async def test_excluded_items_are_filtered_server_side(self, store, encoder):
        """Trimming after retrieval would shorten the rail for a heavy user -
        exactly the user whose rail must not go empty."""
        points = [point(f"Item {n}", Domain.MOVIE, encoder) for n in range(5)]
        await store.upsert(points)
        excluded = {points[0].item_id, points[1].item_id}

        hits = await store.search(points[0].vector, limit=3, exclude_item_ids=excluded)
        assert len(hits) == 3, "the limit must still be filled after exclusion"
        assert not ({hit.item_id for hit in hits} & excluded)

    async def test_upserting_nothing_is_a_no_op(self, store):
        assert await store.upsert([]) == 0

    async def test_limit_is_honoured(self, store, encoder):
        points = [point(f"Item {n}", Domain.MOVIE, encoder) for n in range(10)]
        await store.upsert(points)
        assert len(await store.search(points[0].vector, limit=4)) == 4


class TestBackfill:
    async def test_it_embeds_every_pending_item(self, db_session, store, encoder):
        await ingest_seed_catalog(db_session)
        written = await backfill_embeddings(db_session, store=store, encoder=encoder)
        assert written == SEED_CATALOG_SIZE
        assert await store.count() == SEED_CATALOG_SIZE

    async def test_it_marks_items_as_embedded(self, db_session, store, encoder):
        await ingest_seed_catalog(db_session)
        await backfill_embeddings(db_session, store=store, encoder=encoder)
        pending = (await db_session.scalars(select(Item).where(Item.embedding_id.is_(None)))).all()
        assert pending == []

    async def test_a_second_run_is_a_no_op(self, db_session, store, encoder):
        """Otherwise the nightly job re-embeds the whole catalog every night."""
        await ingest_seed_catalog(db_session)
        await backfill_embeddings(db_session, store=store, encoder=encoder)
        assert await backfill_embeddings(db_session, store=store, encoder=encoder) == 0

    async def test_it_batches_rather_than_encoding_one_at_a_time(self, db_session, store, encoder):
        await ingest_seed_catalog(db_session)
        await backfill_embeddings(db_session, store=store, encoder=encoder, batch_size=25)
        assert [len(call) for call in encoder.calls] == [25, 25, 19]

    async def test_it_re_embeds_an_item_whose_pointer_was_invalidated(
        self, db_session, store, encoder
    ):
        await ingest_seed_catalog(db_session)
        await backfill_embeddings(db_session, store=store, encoder=encoder)

        target = await db_session.scalar(select(Item).limit(1))
        target.embedding_id = None
        await db_session.flush()

        assert await backfill_embeddings(db_session, store=store, encoder=encoder) == 1

    async def test_the_backfill_text_matches_the_ingestion_text(self, db_session):
        """Two implementations of "what text describes this item" would drift,
        and the drift would be invisible: the staleness check would compare text
        the vectors were never built from."""
        await ingest_seed_catalog(db_session)
        stored = await db_session.scalar(select(Item).limit(1))

        assert item_embedding_text(stored) == embedding_text(
            stored.domain,
            CatalogRecord(stored.external_id, stored.title, stored.raw_metadata),
        )

    async def test_an_empty_catalog_is_a_no_op(self, db_session, store, encoder):
        assert await backfill_embeddings(db_session, store=store, encoder=encoder) == 0


@pytest.mark.slow
class TestTheSharedSpaceIsReal:
    """The claim ADR-0004 actually makes, verified with the real model.

    A fake encoder can prove the plumbing works; only the real one can prove the
    space is shared - that a film and a novel about the same thing land near each
    other, which is the mechanism the entire product rests on.
    """

    @pytest.fixture(scope="class")
    def real_encoder(self):
        return get_encoder()

    def _vector(self, real_encoder, domain: Domain, title: str, **metadata):
        text = embedding_text(domain, CatalogRecord("x", title, metadata))
        return real_encoder.encode([text])[0]

    @staticmethod
    def _similarity(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    def test_the_model_produces_the_dimension_the_store_expects(self, real_encoder):
        assert len(real_encoder.encode(["anything"])[0]) == EMBEDDING_DIM

    def test_vectors_are_normalized(self, real_encoder):
        """Cosine as a plain dot product depends on it, and so does comparing
        vectors written by different batches."""
        vector = real_encoder.encode(["a calm ambient record"])[0]
        assert sum(value * value for value in vector) == pytest.approx(1.0, abs=1e-3)

    def test_a_film_and_a_novel_about_the_same_thing_land_near_each_other(self, real_encoder):
        film = self._vector(
            real_encoder,
            Domain.MOVIE,
            "Solaris",
            overview="A psychologist on a space station orbiting a sentient ocean confronts a "
            "manifestation of his dead wife. Mournful, about grief rather than space.",
        )
        novel = self._vector(
            real_encoder,
            Domain.BOOK,
            "Solaris",
            description="Scientists orbiting a sentient ocean discover it reads them better "
            "than they read it. About the limits of understanding.",
        )
        unrelated = self._vector(
            real_encoder,
            Domain.RECIPE,
            "Kimchi fried rice",
            description="Leftover rice, sour kimchi and a fried egg. Ten minutes.",
        )
        assert self._similarity(film, novel) > self._similarity(film, unrelated)

    def test_mood_carries_across_domains(self, real_encoder):
        """The specific mechanism the product claims: mellow music should sit
        closer to a quiet film than to a loud one, across the domain boundary."""
        mellow_record = self._vector(
            real_encoder,
            Domain.MUSIC,
            "Carrie and Lowell",
            description="Whispered guitar songs about grief and loss. Quiet, still, sad.",
        )
        quiet_film = self._vector(
            real_encoder,
            Domain.MOVIE,
            "Lost in Translation",
            overview="Two insomniac strangers drift through Tokyo. Melancholy and quiet, "
            "about the space between people.",
        )
        loud_film = self._vector(
            real_encoder,
            Domain.MOVIE,
            "The Raid",
            overview="A police team fights its way down a tower block floor by floor. "
            "Relentless, violent, pure kinetic energy.",
        )
        assert self._similarity(mellow_record, quiet_film) > self._similarity(
            mellow_record, loud_film
        )

    def test_the_same_text_always_embeds_identically(self, real_encoder):
        """Non-determinism here would invalidate embeddings on every refresh."""
        text = "A calm, spacious ambient record."
        assert real_encoder.encode([text])[0] == real_encoder.encode([text])[0]
