"""The `items` table: catalog-level and shared across users."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import Domain, enum_column


class Item(Base):
    __tablename__ = "items"
    # Unnamed on purpose: the naming convention in app/db/base.py generates
    # uq_items_domain_external_id, so migrations have a stable target.
    __table_args__ = (UniqueConstraint("domain", "external_id"),)

    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    domain: Mapped[Domain] = mapped_column(enum_column(Domain, "domain"), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    # Whatever the source API returned, unflattened.
    raw_metadata: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    # Point id in the vector store; null until embedded.
    embedding_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    external_id: Mapped[str] = mapped_column(Text, nullable=False)
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
