"""Wire contracts for the HTTP surface, mirroring docs/API_SPEC.md.

Separate from the ORM models on purpose: the models are the storage shape and are
free to change (a column added for the taste vector, an index, a denormalization)
without that leaking into a contract the frontend has already shipped against.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import Domain, EventSource, MoodTag, Rating


class EventCreate(BaseModel):
    """The body of POST /api/v1/events.

    `extra="ignore"` rather than `"forbid"`: `timestamp` is server-assigned, and a
    client that echoes back a full event object should have that field ignored,
    not be rejected. Unknown *enum values* are still a 422 - the strictness that
    matters is on the values, not on the key set.
    """

    model_config = ConfigDict(extra="ignore")

    domain: Domain
    item_id: uuid.UUID
    rating: Rating
    # Null is meaningful: the user skipped the non-blocking check-in. That is a
    # legitimate outcome, not missing data to be imputed.
    mood_tag: MoodTag | None = None
    # First-run onboarding picks send `seed`, which is why taste seeding needs no
    # endpoint of its own (ADR-0010).
    source: EventSource = EventSource.MANUAL


class EventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    event_id: uuid.UUID
    user_id: uuid.UUID
    domain: Domain
    item_id: uuid.UUID
    timestamp: datetime
    rating: Rating
    mood_tag: MoodTag | None
    source: EventSource


class ItemSummary(BaseModel):
    """One row in the "log something" picker. Deliberately not the whole Item:
    `raw_metadata` is upstream-shaped and `embedding_id` is an internal detail."""

    item_id: uuid.UUID
    domain: Domain
    title: str
    subtitle: str | None = None
    image_url: str | None = None


class ItemSearchResponse(BaseModel):
    items: list[ItemSummary] = Field(default_factory=list)
