"""Catalog ingestion: normalize upstream records and upsert them idempotently.

Every catalog source - TMDB, Spotify, Google Books, Yelp, or a bundled seed file -
normalizes to `CatalogRecord` and lands through `upsert_items`. Sources therefore
own only "how do I talk to this API"; nothing about persistence, deduplication or
embedding invalidation is reimplemented per source.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Item
from app.models.enums import Domain

# Keys that carry meaning in a semantic space. Everything else an upstream API
# returns - ids, urls, popularity scores, image paths - is noise to an encoder,
# and including it would make two unrelated items look similar because they share
# a CDN host. `raw_metadata` still stores the full payload; this only governs
# what is *described* to the model.
DESCRIPTIVE_KEYS = (
    "overview",
    "description",
    "summary",
    # What visitors actually said. For restaurants this is the only real taste
    # signal - a place's name and category say what it is, reviews say what it is
    # *like*. Sources that supply it must cap the length (see ADR-0021); unbounded
    # review text would swamp the encoder's window and crowd out every other key.
    "reviews",
    "subtitle",
    "genres",
    "categories",
    "artists",
    "authors",
    "cuisine",
    "ingredients",
    "tags",
    "year",
)


@dataclass(frozen=True)
class CatalogRecord:
    """One normalized upstream record, before it becomes an `Item`."""

    external_id: str
    title: str
    raw_metadata: dict[str, Any] = field(default_factory=dict)


def _describe(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list | tuple):
        return ", ".join(_describe(element) for element in value if element is not None)
    if isinstance(value, dict):
        # Upstream taxonomies are usually [{"name": "sci-fi"}, ...].
        return _describe(value.get("name") or value.get("title") or "")
    return str(value)


def embedding_text(domain: Domain, record: CatalogRecord) -> str:
    """The single string handed to the shared encoder.

    One format for all five domains, deliberately (ADR-0004). The space is only
    shared if every domain is described the same way; a per-domain template would
    cluster items by their template rather than by their meaning, and the
    cross-domain influence that is the whole product would degrade into noise.

    Iteration order follows DESCRIPTIVE_KEYS, not the dict's, so that a source
    reordering its JSON keys does not change the text and needlessly invalidate
    every embedding on the next refresh.
    """
    parts = [record.title, f"A {domain.value}."]
    for key in DESCRIPTIVE_KEYS:
        value = record.raw_metadata.get(key)
        if value in (None, "", [], {}):
            continue
        described = _describe(value).strip()
        if described:
            parts.append(described)
    return " ".join(parts)


def _dedupe(records: Iterable[CatalogRecord]) -> list[CatalogRecord]:
    """Last write wins.

    Postgres raises "ON CONFLICT DO UPDATE command cannot affect row a second
    time" if one statement carries the same conflict key twice, and upstream
    pagination genuinely does return an item on two consecutive pages when the
    underlying result set shifts between requests.
    """
    by_external_id: dict[str, CatalogRecord] = {}
    for record in records:
        by_external_id[record.external_id] = record
    return list(by_external_id.values())


async def upsert_items(
    session: AsyncSession,
    domain: Domain,
    records: Sequence[CatalogRecord],
) -> int:
    """Insert or refresh `records` in `domain`. Returns the number of rows written.

    Keyed on the natural key (domain, external_id) rather than on item_id, so a
    refresh preserves item_id - events and recommendations hold it as a foreign
    key, and churning it would orphan every row referencing the item.
    """
    deduped = _dedupe(records)
    if not deduped:
        return 0

    # Read the current embedding text before writing, so the update can tell a
    # material change from a no-op refresh (see below).
    existing = {
        item.external_id: item
        for item in await session.scalars(
            select(Item).where(
                Item.domain == domain,
                Item.external_id.in_([record.external_id for record in deduped]),
            )
        )
    }

    stale: list[str] = []
    rows = []
    for record in deduped:
        previous = existing.get(record.external_id)
        if previous is not None and previous.embedding_id is not None:
            before = embedding_text(
                domain, CatalogRecord(record.external_id, previous.title, previous.raw_metadata)
            )
            if before != embedding_text(domain, record):
                # The description the encoder saw has changed, so the stored
                # vector no longer represents this item. Null the pointer and let
                # the backfill re-embed it. Not doing this leaves a catalog that
                # looks embedded and is quietly wrong.
                stale.append(record.external_id)
        rows.append(
            {
                "domain": domain,
                "title": record.title,
                "external_id": record.external_id,
                "raw_metadata": record.raw_metadata,
            }
        )

    statement = insert(Item).values(rows)
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=["domain", "external_id"],
            set_={
                "title": statement.excluded.title,
                "raw_metadata": statement.excluded.raw_metadata,
                # Item.last_updated carries onupdate=func.now(), but onupdate is
                # an ORM-level hook and does not fire for a Core
                # insert().on_conflict_do_update(), so it is set explicitly here.
                "last_updated": func.now(),
            },
        )
    )

    if stale:
        for external_id in stale:
            item = existing[external_id]
            item.embedding_id = None
    await session.flush()
    # expire_on_commit=False means callers holding an Item see stale values
    # after a Core UPDATE unless the identity map is invalidated.
    for item in existing.values():
        session.expire(item)
    return len(deduped)


def records_from_json(path) -> dict[Domain, list[CatalogRecord]]:
    """Load a bundled catalog file: {"movie": [{external_id, title, ...}, ...]}.

    This is what makes the pipeline runnable with no API keys at all. Every
    key beyond external_id/title is kept verbatim as raw_metadata, exactly as an
    upstream payload would be.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    catalog: dict[Domain, list[CatalogRecord]] = {}
    for raw_domain, entries in payload.items():
        domain = Domain(raw_domain)
        catalog[domain] = [
            CatalogRecord(
                external_id=entry["external_id"],
                title=entry["title"],
                raw_metadata={
                    key: value
                    for key, value in entry.items()
                    if key not in ("external_id", "title")
                },
            )
            for entry in entries
        ]
    return catalog
