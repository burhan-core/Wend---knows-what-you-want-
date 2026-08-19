"""Qdrant, behind an interface narrow enough to replace.

ADR-0002 chose Postgres + Qdrant over pgvector, and explicitly noted pgvector
would work at this scale. Keeping the vector store behind this module is what
makes that choice reversible, so nothing above it imports qdrant_client.

The collection holds one point per item: 768-dim, cosine distance, with
`item_id`, `domain` and `title` in the payload (docs/DATA_MODEL.md). Payload
filtering on `domain` is first-class here, which is the reason Qdrant won.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import AsyncQdrantClient, models

from app.config import get_settings
from app.models.enums import Domain
from app.services.embedding import EMBEDDING_DIM

ITEMS_COLLECTION = "items"


@dataclass(frozen=True)
class ItemPoint:
    """One catalog item as it lives in the vector store."""

    item_id: uuid.UUID
    domain: Domain
    title: str
    vector: list[float]


@dataclass(frozen=True)
class SearchHit:
    item_id: uuid.UUID
    domain: Domain
    title: str
    score: float


@lru_cache(maxsize=1)
def get_vector_client() -> AsyncQdrantClient:
    return AsyncQdrantClient(url=get_settings().vector_db_url)


class VectorStore:
    def __init__(
        self,
        client: AsyncQdrantClient | None = None,
        collection: str = ITEMS_COLLECTION,
    ) -> None:
        self._client = client or get_vector_client()
        self._collection = collection

    async def ensure_collection(self) -> None:
        """Idempotent bootstrap, so a clean environment needs no manual setup."""
        if await self._client.collection_exists(self._collection):
            return
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIM,
                # Cosine, matching normalize_embeddings=True in the encoder.
                # Mismatching these is silent: retrieval still returns results,
                # they are just subtly wrong, and nothing fails to alert you.
                distance=models.Distance.COSINE,
            ),
        )
        # domain is filtered on every single retrieval; without the index Qdrant
        # falls back to a full scan once the catalog is large.
        await self._client.create_payload_index(
            collection_name=self._collection,
            field_name="domain",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    async def upsert(self, points: list[ItemPoint]) -> int:
        if not points:
            return 0
        await self._client.upsert(
            collection_name=self._collection,
            points=[
                models.PointStruct(
                    # The point id *is* the item id. A separate id would need its
                    # own mapping table and could drift out of sync with Postgres.
                    id=str(point.item_id),
                    vector=point.vector,
                    payload={
                        "item_id": str(point.item_id),
                        "domain": point.domain.value,
                        "title": point.title,
                    },
                )
                for point in points
            ],
            wait=True,
        )
        return len(points)

    async def fetch_vectors(self, item_ids: list[uuid.UUID]) -> dict[uuid.UUID, list[float]]:
        """Look up stored vectors by item id.

        The taste vector is an aggregate of items the user has already rated, so
        it needs their vectors back rather than a similarity search. Items with no
        point - never embedded, or embedded since invalidated - are simply absent
        from the result; the caller decides what to do about a gap.
        """
        if not item_ids:
            return {}
        points = await self._client.retrieve(
            collection_name=self._collection,
            ids=[str(item_id) for item_id in item_ids],
            with_vectors=True,
            with_payload=False,
        )
        return {uuid.UUID(str(point.id)): list(point.vector) for point in points}

    async def search(
        self,
        vector: list[float],
        domain: Domain | None = None,
        limit: int = 20,
        exclude_item_ids: set[uuid.UUID] | None = None,
    ) -> list[SearchHit]:
        """ANN search, optionally confined to one domain.

        `exclude_item_ids` is applied server-side rather than by trimming the
        result list: filtering after retrieval silently shortens the response
        when a user has rated many items, which is exactly the heavy user whose
        rails must not go empty.
        """
        conditions: list[models.Condition] = []
        if domain is not None:
            conditions.append(
                models.FieldCondition(key="domain", match=models.MatchValue(value=domain.value))
            )
        query_filter = models.Filter(
            must=conditions or None,
            must_not=(
                [models.HasIdCondition(has_id=[str(item_id) for item_id in exclude_item_ids])]
                if exclude_item_ids
                else None
            ),
        )

        response = await self._client.query_points(
            collection_name=self._collection,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            SearchHit(
                item_id=uuid.UUID(point.payload["item_id"]),
                domain=Domain(point.payload["domain"]),
                title=point.payload["title"],
                score=point.score,
            )
            for point in response.points
        ]

    async def count(self) -> int:
        return (await self._client.count(self._collection, exact=True)).count

    async def drop(self) -> None:
        """Test and maintenance use only."""
        if await self._client.collection_exists(self._collection):
            await self._client.delete_collection(self._collection)
