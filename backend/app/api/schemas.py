"""Wire contracts for the HTTP surface, mirroring docs/API_SPEC.md.

Separate from the ORM models on purpose: the models are the storage shape and are
free to change (a column added for the taste vector, an index, a denormalization)
without that leaking into a contract the frontend has already shipped against.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import Domain, EventSource, MoodTag, Rating, RecFeedback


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


class RecommendedItem(BaseModel):
    rec_id: uuid.UUID
    item_id: uuid.UUID
    title: str
    score: float
    rank: int
    why: str | None = None


class RecommendationsResponse(BaseModel):
    domain: Domain
    # Returned deliberately: a client - or a screenshot in an interview - should
    # be able to say which model produced a given ranking (docs/API_SPEC.md).
    model_version: str
    items: list[RecommendedItem] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    feedback: RecFeedback


class FeedbackResponse(BaseModel):
    rec_id: uuid.UUID
    feedback: RecFeedback


class MoodStateResponse(BaseModel):
    dominant: MoodTag | None
    confidence: float
    sampled_events: int


class RailItem(BaseModel):
    item_id: uuid.UUID
    title: str
    why: str | None = None
    image_url: str | None = None
    rec_id: uuid.UUID


class Rail(BaseModel):
    domain: Domain
    items: list[RailItem] = Field(default_factory=list)


class DriftResponse(BaseModel):
    """Inert until Phase 2 (docs/API_SPEC.md). Present in the contract from the
    start so the client renders the panel now and the values start moving later,
    rather than the shape changing under a shipped frontend."""

    changepoint_detected: bool = False
    last_changepoint_at: datetime | None = None
    active_cluster: int = 0


class DashboardResponse(BaseModel):
    mood_state: MoodStateResponse
    rails: list[Rail] = Field(default_factory=list)
    drift: DriftResponse = Field(default_factory=DriftResponse)


class DriftPointResponse(BaseModel):
    t: datetime
    x: float
    y: float
    is_changepoint: bool


class DriftChangepointResponse(BaseModel):
    t: datetime
    probability: float
    summary: str


class TasteDriftResponse(BaseModel):
    """The trajectory behind the drift panel.

    Returns an empty `points` array rather than an error when there is not yet
    enough history (docs/API_SPEC.md): a new account is a normal state, not a
    failure the client should have to render differently.
    """

    projection: str
    points: list[DriftPointResponse] = Field(default_factory=list)
    changepoints: list[DriftChangepointResponse] = Field(default_factory=list)
