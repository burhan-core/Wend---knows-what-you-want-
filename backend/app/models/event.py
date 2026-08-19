"""The `events` table: one unified shape for all five domains."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import Domain, EventSource, MoodTag, Rating, enum_column


class Event(Base):
    __tablename__ = "events"
    # The taste vector, the drift trajectory and the dashboard all read a user's
    # events in time order.
    __table_args__ = (Index("ix_events_user_id_timestamp", "user_id", text("timestamp DESC")),)

    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.user_id"), nullable=False)
    # Denormalized from the item for query speed and for auditability if an item
    # is later re-domained.
    domain: Mapped[Domain] = mapped_column(enum_column(Domain, "domain"), nullable=False)
    item_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("items.item_id"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        # clock_timestamp(), NOT now(). Postgres freezes now() at the start of
        # the transaction, so every event written in one transaction gets a
        # byte-identical timestamp. That is fatal here rather than untidy: the
        # Phase 2 changepoint detector reads events in time order, and identical
        # timestamps make the tiebreak a random uuid4 primary key - which
        # shuffles the series it is trying to find structure in. It bites
        # wherever events arrive in batches: ADR-0010 onboarding picks, and the
        # Spotify history import. clock_timestamp() advances within the
        # transaction and is the only one of the two that means "when this
        # happened" rather than "when this unit of work began".
        server_default=text("clock_timestamp()"),
        nullable=False,
    )
    rating: Mapped[Rating] = mapped_column(enum_column(Rating, "rating"), nullable=False)
    # Null is meaningful: the user skipped the check-in.
    mood_tag: Mapped[MoodTag | None] = mapped_column(
        enum_column(MoodTag, "mood_tag"), nullable=True
    )
    source: Mapped[EventSource] = mapped_column(
        enum_column(EventSource, "event_source"),
        nullable=False,
        default=EventSource.MANUAL,
    )
