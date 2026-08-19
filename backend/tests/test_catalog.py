"""Catalog upsert: idempotent ingestion keyed on (domain, external_id)."""

import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import CatalogRecord, embedding_text, upsert_items
from app.models import Item
from app.models.enums import Domain


def record(external_id: str, title: str, **metadata) -> CatalogRecord:
    return CatalogRecord(external_id=external_id, title=title, raw_metadata=metadata)


async def test_upsert_inserts_new_items(db_session):
    written = await upsert_items(
        db_session, Domain.MOVIE, [record("tmdb:1", "Solaris"), record("tmdb:2", "Stalker")]
    )
    assert written == 2
    titles = (await db_session.scalars(select(Item.title).order_by(Item.title))).all()
    assert list(titles) == ["Solaris", "Stalker"]


async def test_upsert_is_idempotent(db_session):
    """A nightly refresh re-sees the whole catalog; it must not duplicate it."""
    for _ in range(3):
        await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris")])
    count = await db_session.scalar(select(func.count()).select_from(Item))
    assert count == 1


async def test_upsert_updates_a_changed_title(db_session):
    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris")])
    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris (1972)")])
    item = await db_session.scalar(select(Item))
    assert item.title == "Solaris (1972)"


async def test_upsert_preserves_the_item_id_across_refreshes(db_session):
    """events and recommendations hold item_id as a foreign key; churning it
    would orphan every row that references the item."""
    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris")])
    original = (await db_session.scalar(select(Item))).item_id

    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris", year=1972)])
    assert (await db_session.scalar(select(Item))).item_id == original


async def test_the_same_external_id_in_two_domains_is_two_items(db_session):
    """Uniqueness is (domain, external_id) - upstream ids collide across sources."""
    await upsert_items(db_session, Domain.MOVIE, [record("42", "Solaris")])
    await upsert_items(db_session, Domain.BOOK, [record("42", "Solaris")])
    assert await db_session.scalar(select(func.count()).select_from(Item)) == 2


async def test_a_batch_repeating_one_external_id_does_not_explode(db_session):
    """Upstream pagination can return the same record twice; ON CONFLICT alone
    cannot handle a duplicate within a single statement."""
    written = await upsert_items(
        db_session,
        Domain.MOVIE,
        [record("tmdb:1", "Solaris"), record("tmdb:1", "Solaris (1972)")],
    )
    assert written == 1
    item = await db_session.scalar(select(Item))
    assert item.title == "Solaris (1972)"  # last write wins


async def test_an_empty_batch_is_a_no_op(db_session):
    assert await upsert_items(db_session, Domain.MOVIE, []) == 0


async def test_a_refresh_that_changes_the_embedding_text_invalidates_the_embedding(db_session):
    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris")])
    item = await db_session.scalar(select(Item))
    item.embedding_id = "point-1"
    await db_session.flush()

    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris", overview="Kelvin.")])
    await db_session.refresh(item)
    assert item.embedding_id is None, "changed text must be re-embedded, not left stale"


async def test_a_refresh_that_changes_nothing_keeps_the_embedding(db_session):
    """Otherwise every nightly refresh would re-embed the entire catalog."""
    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris", year=1972)])
    item = await db_session.scalar(select(Item))
    item.embedding_id = "point-1"
    await db_session.flush()

    await upsert_items(db_session, Domain.MOVIE, [record("tmdb:1", "Solaris", year=1972)])
    await db_session.refresh(item)
    assert item.embedding_id == "point-1"


class TestEmbeddingText:
    """The text handed to the shared encoder. One format for all five domains
    (ADR-0004): the space is only shared if every domain is described the same way."""

    def test_it_leads_with_the_title(self):
        assert embedding_text(Domain.MOVIE, record("x", "Solaris")).startswith("Solaris")

    def test_it_names_the_domain(self):
        text = embedding_text(Domain.MOVIE, record("x", "Solaris"))
        assert "movie" in text.lower()

    def test_it_folds_in_descriptive_metadata(self):
        text = embedding_text(
            Domain.MOVIE, record("x", "Solaris", overview="A psychologist.", genres=["sci-fi"])
        )
        assert "A psychologist." in text
        assert "sci-fi" in text

    def test_it_ignores_non_descriptive_metadata(self):
        """Ids and urls are noise in a semantic space, not signal."""
        text = embedding_text(
            Domain.MOVIE, record("x", "Solaris", image_url="https://e.test/a.jpg", popularity=9.9)
        )
        assert "https://e.test/a.jpg" not in text

    def test_it_is_stable_regardless_of_metadata_key_order(self):
        """Otherwise dict ordering alone would invalidate embeddings on refresh."""
        a = embedding_text(Domain.MOVIE, record("x", "S", overview="o", genres=["g"]))
        b = embedding_text(Domain.MOVIE, record("x", "S", genres=["g"], overview="o"))
        assert a == b

    @pytest.mark.parametrize("domain", list(Domain))
    def test_every_domain_produces_text(self, domain):
        assert embedding_text(domain, record("x", "Something")).strip()
