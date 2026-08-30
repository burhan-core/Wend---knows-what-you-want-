"""clock_timestamp for event and recommendation times

Revision ID: 3fbca259e22d
Revises: 246b090fb707
Create Date: 2026-08-19 17:21:03.896496

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "3fbca259e22d"
down_revision: str | None = "246b090fb707"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """now() is frozen at transaction start; clock_timestamp() is not.

    Every event written in one transaction was getting a byte-identical
    timestamp, which erases the ordering the Phase 2 changepoint detector reads.
    See the comment on Event.timestamp for the full reasoning.
    """
    op.alter_column(
        "events",
        "timestamp",
        server_default=sa.text("clock_timestamp()"),
        existing_type=sa.DateTime(timezone=True),
        existing_nullable=False,
    )
    op.alter_column(
        "recommendations",
        "shown_at",
        server_default=sa.text("clock_timestamp()"),
        existing_type=sa.DateTime(timezone=True),
        existing_nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        "events",
        "timestamp",
        server_default=sa.text("now()"),
        existing_type=sa.DateTime(timezone=True),
        existing_nullable=False,
    )
    op.alter_column(
        "recommendations",
        "shown_at",
        server_default=sa.text("now()"),
        existing_type=sa.DateTime(timezone=True),
        existing_nullable=False,
    )
