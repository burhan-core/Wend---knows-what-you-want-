"""The `events` table: one unified shape for all five domains."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, func, text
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
        DateTime(timezone=True), server_default=func.now(), nullable=False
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
