"""The bundled catalog: the thing that makes Phase 1 runnable with no API keys."""

import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.seed_catalog import ingest_seed_catalog, load_seed_catalog
from app.models import Item
from app.models.enums import Domain


def test_the_catalog_covers_every_domain():
    """A gap here would silently make one rail permanently empty."""
    assert set(load_seed_catalog()) == set(Domain)


def test_every_domain_has_enough_items_to_retrieve_from():
    """ANN retrieval over three items is not a demonstration of anything."""
    for domain, records in load_seed_catalog().items():
        assert len(records) >= 10, f"{domain.value} has only {len(records)}"


def test_external_ids_are_unique_within_a_domain():
    for domain, records in load_seed_catalog().items():
        ids = [record.external_id for record in records]
        assert len(ids) == len(set(ids)), f"duplicate external_id in {domain.value}"


def test_every_record_produces_substantive_embedding_text():
    """A title-only record embeds to almost nothing and pollutes the space."""
    for domain, records in load_seed_catalog().items():
        for record in records:
            text = embedding_text(domain, record)
            assert len(text) > 80, f"{record.title} embeds from only: {text!r}"


async def test_ingesting_the_catalog_writes_every_item(db_session):
    written = await ingest_seed_catalog(db_session)
    stored = await db_session.scalar(select(func.count()).select_from(Item))
    assert stored == written
    assert written == sum(len(records) for records in load_seed_catalog().values())


async def test_ingesting_twice_is_idempotent(db_session):
    """It runs at every boot in development; it must not grow the catalog."""
    await ingest_seed_catalog(db_session)
    first = await db_session.scalar(select(func.count()).select_from(Item))
    await ingest_seed_catalog(db_session)
    assert await db_session.scalar(select(func.count()).select_from(Item)) == first


@pytest.mark.parametrize("domain", list(Domain))
async def test_every_domain_lands_in_the_database(db_session, domain):
    await ingest_seed_catalog(db_session)
    count = await db_session.scalar(
        select(func.count()).select_from(Item).where(Item.domain == domain)
    )
    assert count >= 10
