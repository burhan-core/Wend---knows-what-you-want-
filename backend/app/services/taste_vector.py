"""The user's taste vector: one point in the shared embedding space (ADR-0004).

A weighted combination of the embeddings of everything the user has rated, in the
same coordinates items are retrieved from. That is the whole mechanism behind
cross-domain influence - there is no per-domain profile and no translation step,
so a run of mellow records moves the point that films are retrieved around.

The two weights that shape it:

- **Rating weight.** How much this rating says about what the user wants more of.
- **Seed multiplier** (ADR-0010). Onboarding picks are self-image, not behaviour,
  so they decay as real behaviour accumulates.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.vector_store import VectorStore
from app.models import Event
from app.models.enums import Domain, EventSource, Rating

# How much each rating pulls the vector.
#
# `loved` and `liked` pull toward the item. `disliked` pushes away: in a space
# where direction is meaning, the opposite of an item genuinely is a useful place
# to move, and discarding dislikes throws away the user's clearest signal. It is
# smaller in magnitude than `loved` because "not this" constrains far less than
# "this" - the space of things that are not a horror film is nearly everything.
#
# `neutral` is exactly zero, deliberately. It is the rating for "I logged this
# and felt nothing", and treating it as weak approval would let indifference
# accumulate into a preference over enough logs.
RATING_WEIGHTS: dict[Rating, float] = {
    Rating.LOVED: 1.0,
    Rating.LIKED: 0.6,
    Rating.NEUTRAL: 0.0,
    Rating.DISLIKED: -0.4,
}

# ADR-0010: at zero real events the seed *is* the vector; by ~15 real logs it
# contributes half; by 100 it is effectively noise. Asserted, not established -
# the ADR is explicit that this is a guess to be tuned against synthetic personas.
SEED_HALF_LIFE_EVENTS = 15


def seed_multiplier(real_event_count: int, k: int = SEED_HALF_LIFE_EVENTS) -> float:
    """ADR-0010's decay: alpha = k / (k + n_real).

    Count-based rather than time-based on purpose, so a user who logs nothing for
    two months does not drift toward an empty vector through inactivity alone.
    """
    return k / (k + max(real_event_count, 0))


@dataclass(frozen=True)
class TasteVector:
    """The computed vector plus what it was computed from.

    The provenance is not decoration: a rail the user finds baffling should be
    explainable by how few events, or how seed-dominated, the vector still is.
    """

    vector: list[float]
    event_count: int
    real_event_count: int
    seed_multiplier: float


def _normalize(vector: list[float]) -> list[float] | None:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm < 1e-9:
        # Everything cancelled out - a user whose loves and dislikes are exact
        # opposites, or one who has rated everything neutral. There is no
        # meaningful direction here, and returning the zero vector would send
        # ANN search off in whatever direction the index happened to favour.
        return None
    return [value / norm for value in vector]


async def compute_taste_vector(
    session: AsyncSession,
    user_id: uuid.UUID,
    store: VectorStore | None = None,
    domain: Domain | None = None,
) -> TasteVector | None:
    """The user's current taste vector, or None if there is not enough signal.

    `domain` restricts which *events* contribute, not which items are retrieved
    later. It exists for diagnostics and for Phase 2 clustering; the default -
    every domain - is the one the product actually runs on, because confining the
    vector to a single domain is exactly the cross-domain influence being
    switched off.
    """
    store = store or VectorStore()

    query = select(Event).where(Event.user_id == user_id)
    if domain is not None:
        query = query.where(Event.domain == domain)
    events = (await session.scalars(query)).all()
    if not events:
        return None

    real_event_count = await session.scalar(
        select(func.count())
        .select_from(Event)
        .where(Event.user_id == user_id, Event.source != EventSource.SEED)
    )
    alpha = seed_multiplier(real_event_count)

    vectors = await store.fetch_vectors([event.item_id for event in events])

    accumulator: list[float] | None = None
    contributing = 0
    for event in events:
        vector = vectors.get(event.item_id)
        if vector is None:
            # Rated an item that is not embedded yet. Skipping is right: the
            # alternative is inventing coordinates for it, which would move the
            # taste vector somewhere the user never went.
            continue
        weight = RATING_WEIGHTS[event.rating]
        if event.source is EventSource.SEED:
            weight *= alpha
        if weight == 0.0:
            continue

        if accumulator is None:
            accumulator = [0.0] * len(vector)
        for index, value in enumerate(vector):
            accumulator[index] += weight * value
        contributing += 1

    if accumulator is None:
        return None

    normalized = _normalize(accumulator)
    if normalized is None:
        return None

    # Normalized rather than averaged: the vector is used only as a *direction*
    # for cosine retrieval, so its magnitude carries no meaning, and normalizing
    # keeps a user with 400 events directly comparable to one with 4.
    return TasteVector(
        vector=normalized,
        event_count=contributing,
        real_event_count=real_event_count,
        seed_multiplier=alpha,
    )
