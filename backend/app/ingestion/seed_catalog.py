"""The bundled starter catalog: 69 items across all five domains, no API keys.

Why this exists. Slice 1C's upstream clients (TMDB, Spotify, Google Books, Yelp)
need credentials that a reviewer cloning this repo does not have, and Phase 1
cannot embed items it does not have. A catalog that ships with the repo means the
embedding, retrieval and ranking pipeline is runnable end to end from a clean
checkout - which is also what makes those layers testable against real vectors
rather than against mocks.

The upstream clients replace this as the *source*; they do not replace the
pipeline below it, because everything downstream consumes `CatalogRecord`.
"""

from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, records_from_json, upsert_items
from app.models.enums import Domain

SEED_CATALOG_PATH = Path(__file__).parent / "data" / "seed_catalog.json"


def load_seed_catalog() -> dict[Domain, list[CatalogRecord]]:
    return records_from_json(SEED_CATALOG_PATH)


async def ingest_seed_catalog(session: AsyncSession) -> int:
    """Upsert the whole bundled catalog. Idempotent, so it is safe at every boot."""
    total = 0
    for domain, records in load_seed_catalog().items():
        total += await upsert_items(session, domain, records)
    return total
