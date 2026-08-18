"""ORM models. Importing this package registers every table on Base.metadata,
which is what lets Alembic autogenerate see the full schema."""

from app.models.event import Event
from app.models.item import Item
from app.models.recommendation import Recommendation
from app.models.user import User

__all__ = ["Event", "Item", "Recommendation", "User"]
