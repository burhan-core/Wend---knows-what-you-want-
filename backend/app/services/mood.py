"""The mood state behind the dashboard's background colour.

Deliberately simple and deliberately honest: it is the modal mood tag over the
user's recent check-ins, with the share of that mode reported as `confidence`.
No model, because there is nothing here a model would add - the user told us the
mood directly, and the only real question is how consistent they have been.

`mood_tag` is nullable and skipping the check-in is a legitimate outcome, so
skipped events are excluded from the sample rather than imputed. Imputing them
would manufacture a mood the user declined to give.
"""

from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Event
from app.models.enums import MoodTag

# Recent, not lifetime: the background colour is meant to track how the user is
# now. Long enough that one outlying evening cannot flip it, short enough that a
# genuine change shows up within a week or so of ordinary logging.
MOOD_WINDOW_EVENTS = 20


@dataclass(frozen=True)
class MoodState:
    dominant: MoodTag | None
    confidence: float
    sampled_events: int


async def current_mood(session: AsyncSession, user_id: uuid.UUID) -> MoodState:
    """The modal recent mood. `dominant` is None on a cold account, and the
    client falls back to the neutral gray-blue palette (docs/API_SPEC.md)."""
    tags = (
        await session.scalars(
            select(Event.mood_tag)
            .where(Event.user_id == user_id, Event.mood_tag.is_not(None))
            .order_by(Event.timestamp.desc())
            .limit(MOOD_WINDOW_EVENTS)
        )
    ).all()
    if not tags:
        return MoodState(dominant=None, confidence=0.0, sampled_events=0)

    counts = Counter(tags)
    # Ties broken by the tag's own order rather than by dict insertion, so the
    # background colour cannot flicker between two equally-common moods across
    # otherwise identical requests.
    dominant = min(
        (tag for tag, count in counts.items() if count == max(counts.values())),
        key=lambda tag: list(MoodTag).index(tag),
    )
    return MoodState(
        dominant=dominant,
        confidence=counts[dominant] / len(tags),
        sampled_events=len(tags),
    )
