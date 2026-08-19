"""Embed every catalog item that is not yet embedded.

Driven by `items.embedding_id IS NULL`, which is set by the catalog upsert: a
new item has never been embedded, and a refreshed one whose description
materially changed has had its pointer nulled (app/ingestion/catalog.py). That
makes this job resumable by construction - it can be killed halfway and the next
run picks up exactly the remainder, with no cursor to persist.
"""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.vector_store import ItemPoint, VectorStore
from app.ingestion.catalog import CatalogRecord, embedding_text
from app.models import Item
from app.services.embedding import Encoder, get_encoder

logger = logging.getLogger(__name__)

# Big enough that the per-batch overhead is irrelevant, small enough that a
# batch fits comfortably in memory alongside the model.
BATCH_SIZE = 64


def item_embedding_text(item: Item) -> str:
    """Re-derive the encoder input from a stored row.

    Deliberately the same function the ingestion path uses, called with the
    stored columns. Two implementations of "what text describes this item" would
    drift, and the drift would be invisible: the vectors would simply be built
    from different text than the staleness check compares.
    """
    return embedding_text(
        item.domain,
        CatalogRecord(
            external_id=item.external_id,
            title=item.title,
            raw_metadata=item.raw_metadata or {},
        ),
    )


async def backfill_embeddings(
    session: AsyncSession,
    store: VectorStore | None = None,
    encoder: Encoder | None = None,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Embed and index every un-embedded item. Returns how many were written."""
    store = store or VectorStore()
    encoder = encoder or get_encoder()
    await store.ensure_collection()

    embedded = 0
    while True:
        pending = (
            await session.scalars(select(Item).where(Item.embedding_id.is_(None)).limit(batch_size))
        ).all()
        if not pending:
            break

        vectors = encoder.encode([item_embedding_text(item) for item in pending])
        await store.upsert(
            [
                ItemPoint(
                    item_id=item.item_id,
                    domain=item.domain,
                    title=item.title,
                    vector=vector,
                )
                for item, vector in zip(pending, vectors, strict=True)
            ]
        )

        # Written only after the point is in the store, and in that order: an
        # item marked embedded but absent from Qdrant is invisible to retrieval
        # forever, while the reverse costs one redundant re-embed.
        for item in pending:
            item.embedding_id = str(item.item_id)
        await session.flush()

        embedded += len(pending)
        logger.info("embedded %d items (%d total)", len(pending), embedded)

    return embedded
