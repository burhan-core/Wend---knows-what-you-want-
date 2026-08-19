"""The `recommendations` table: logged at serve time so the bandit can learn."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import Domain, RecFeedback, enum_column


class Recommendation(Base):
    __tablename__ = "recommendations"

    rec_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.user_id"), nullable=False)
    domain: Mapped[Domain] = mapped_column(enum_column(Domain, "domain"), nullable=False)
    item_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("items.item_id"), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    # Position shown; position bias matters when this becomes training data.
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    shown_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        # clock_timestamp() for the same reason as events.timestamp: a whole
        # rail is logged in one transaction, and now() would stamp every row in
        # it with the same instant, erasing the order they were served in.
        server_default=text("clock_timestamp()"),
        nullable=False,
    )
    # Null means shown but not yet acted on - not the same as a skip.
    feedback: Mapped[RecFeedback | None] = mapped_column(
        enum_column(RecFeedback, "rec_feedback"), nullable=True
    )
