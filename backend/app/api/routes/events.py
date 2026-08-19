"""POST /api/v1/events - one shape for all five domains.

The uniformity is the point: a per-domain variant of this endpoint would make
cross-domain reasoning a special case at every layer above it (docs/API_SPEC.md).
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.api.schemas import EventCreate, EventRead
from app.db.session import get_session
from app.models import Event, Item

router = APIRouter(prefix="/events", tags=["events"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=EventRead)
async def log_event(
    payload: EventCreate,
    user_id: Annotated[uuid.UUID, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> Event:
    item = await session.get(Item, payload.item_id)
    if item is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown item_id")

    # `events.domain` is denormalized from the item for query speed and for
    # auditability if an item is later re-domained. Denormalized data that is
    # allowed to disagree with its source is worse than no denormalization at
    # all, so a mismatch is rejected rather than silently resolved either way.
    if item.domain is not payload.domain:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Item {payload.item_id} is a {item.domain.value}, not a {payload.domain.value}",
        )

    event = Event(
        user_id=user_id,
        domain=payload.domain,
        item_id=payload.item_id,
        rating=payload.rating,
        mood_tag=payload.mood_tag,
        source=payload.source,
    )
    session.add(event)
    # Flush rather than commit: get_session owns the transaction boundary, and
    # this pulls back the server-assigned timestamp and event_id for the response.
    await session.flush()
    await session.refresh(event)
    return event
