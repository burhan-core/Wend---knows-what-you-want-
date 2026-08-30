"""Serving recommendations, and logging them so they can become training signal.

Every served recommendation is written to `recommendations` at serve time. That
is not bookkeeping: docs/DATA_MODEL.md is explicit that a recommendation which
was never recorded as shown cannot teach anything, and the bandit in Phase 3
learns from exactly these rows.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.vector_store import SearchHit, VectorStore
from app.models import Event, Item, Recommendation
from app.models.enums import Domain, Rating
from app.services.ranking import CosineRanker, RankedItem, Ranker, renumber
from app.services.taste_vector import compute_taste_vector

# Retrieve more than is served, so that ranking has something to actually do and
# so post-retrieval filtering cannot empty a rail. With an identity ranker this
# only affects the filtering; it starts mattering the day a real re-ranker lands.
RETRIEVAL_MULTIPLIER = 3
MAX_LIMIT = 50

# A cold account has no taste vector, so there is nothing to retrieve *around*.
COLD_START_VERSION = "cold_start_v0"


@dataclass(frozen=True)
class ServedItem:
    rec_id: uuid.UUID
    item_id: uuid.UUID
    title: str
    score: float
    rank: int
    why: str | None


@dataclass(frozen=True)
class Recommendations:
    domain: Domain
    model_version: str
    items: list[ServedItem]


async def _already_rated(session: AsyncSession, user_id: uuid.UUID) -> set[uuid.UUID]:
    """Everything the user has logged, in any domain.

    Not domain-scoped: an item is excluded from its own domain's rail because the
    user has seen it, and that reason does not change per rail.
    """
    return set(
        await session.scalars(select(Event.item_id).where(Event.user_id == user_id).distinct())
    )


async def _why(
    session: AsyncSession,
    user_id: uuid.UUID,
    hit: SearchHit,
    store: VectorStore,
) -> str | None:
    """The one-line explanation on a card.

    Derived, not generated. ADR-0006 reserves the LLM for phrasing this nicely
    and forbids it from doing the recommending, and the *substance* of the
    explanation is a fact the system already knows: which thing the user liked
    sits nearest this recommendation in the shared space. Computing it here means
    the card is still explainable with no API key configured, and the LLM later
    rewrites a true sentence rather than inventing one.
    """
    liked = (
        await session.scalars(
            select(Event)
            .where(Event.user_id == user_id, Event.rating.in_([Rating.LOVED, Rating.LIKED]))
            .order_by(Event.timestamp.desc())
            .limit(50)
        )
    ).all()
    if not liked:
        return None

    vectors = await store.fetch_vectors([event.item_id for event in liked])
    candidate = (await store.fetch_vectors([hit.item_id])).get(hit.item_id)
    if candidate is None or not vectors:
        return None

    best_event, best_similarity = None, -2.0
    for event in liked:
        vector = vectors.get(event.item_id)
        if vector is None:
            continue
        similarity = sum(x * y for x, y in zip(vector, candidate, strict=True))
        if similarity > best_similarity:
            best_event, best_similarity = event, similarity
    if best_event is None:
        return None

    source = await session.get(Item, best_event.item_id)
    if source is None:
        return None

    verb = "loved" if best_event.rating is Rating.LOVED else "liked"
    if source.domain is hit.domain:
        return f"Because you {verb} {source.title}."
    # The cross-domain case is the product, so it is said out loud rather than
    # phrased identically to a within-domain match.
    return f"Because you {verb} {source.title}, a {source.domain.value} with a similar feel."


async def _cold_start(session: AsyncSession, domain: Domain, limit: int) -> list[SearchHit]:
    """What to show someone who has rated nothing.

    An empty rail is a worse first impression than an unpersonalized one, and
    `model_version` reports `cold_start_v0` so the response never claims this was
    ranked by anything. Ordered by title purely so the fallback is deterministic.
    """
    items = (
        await session.scalars(
            select(Item).where(Item.domain == domain).order_by(Item.title).limit(limit)
        )
    ).all()
    return [
        SearchHit(item_id=item.item_id, domain=item.domain, title=item.title, score=0.0)
        for item in items
    ]


async def recommend(
    session: AsyncSession,
    user_id: uuid.UUID,
    domain: Domain,
    limit: int = 20,
    store: VectorStore | None = None,
    ranker: Ranker | None = None,
) -> Recommendations:
    """Retrieve, rank, log, and return one domain's rail."""
    store = store or VectorStore()
    ranker = ranker or CosineRanker()
    limit = max(1, min(limit, MAX_LIMIT))

    taste = await compute_taste_vector(session, user_id, store=store)
    exclude = await _already_rated(session, user_id)

    if taste is None:
        hits = await _cold_start(session, domain, limit)
        model_version = COLD_START_VERSION
        ranked = renumber(
            [RankedItem(hit=hit, score=hit.score, rank=index + 1) for index, hit in enumerate(hits)]
        )
    else:
        hits = await store.search(
            taste.vector,
            domain=domain,
            limit=limit * RETRIEVAL_MULTIPLIER,
            exclude_item_ids=exclude or None,
        )
        model_version = ranker.model_version
        # Truncate after ranking, then renumber: rank becomes training data, and
        # position bias is only interpretable if it is the position shown.
        ranked = renumber(ranker.rank(hits)[:limit])

    served: list[ServedItem] = []
    for item in ranked:
        row = Recommendation(
            user_id=user_id,
            domain=item.hit.domain,
            item_id=item.hit.item_id,
            score=item.score,
            rank=item.rank,
        )
        session.add(row)
        # Flushed per row so rec_id exists for the response. A recommendation the
        # client can act on but the database never recorded would produce
        # feedback with nowhere to land.
        await session.flush()
        served.append(
            ServedItem(
                rec_id=row.rec_id,
                item_id=item.hit.item_id,
                title=item.hit.title,
                score=item.score,
                rank=item.rank,
                why=await _why(session, user_id, item.hit, store),
            )
        )

    return Recommendations(domain=domain, model_version=model_version, items=served)


class FeedbackAlreadyRecorded(Exception):
    """Raised rather than overwritten: a second reward for one impression would
    double-count in the bandit, and silently taking the newer one hides a client
    bug that is worth surfacing."""


async def record_feedback(
    session: AsyncSession,
    user_id: uuid.UUID,
    rec_id: uuid.UUID,
    feedback,
) -> Recommendation | None:
    row = await session.get(Recommendation, rec_id)
    # Scoped to the user, so an unknown rec_id and another user's rec_id are
    # indistinguishable from outside - a 404 either way, never a probe oracle.
    if row is None or row.user_id != user_id:
        return None
    if row.feedback is not None:
        raise FeedbackAlreadyRecorded
    row.feedback = feedback
    await session.flush()
    return row
