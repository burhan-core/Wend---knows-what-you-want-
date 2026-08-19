"""GET /api/v1/dashboard - everything the home screen needs in one round trip.

One endpoint rather than five, because the mood colour, the rails and the drift
panel are rendered together: fetching them separately would let the background
change colour before the rails under it had loaded.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.api.schemas import (
    DashboardResponse,
    DriftResponse,
    MoodStateResponse,
    Rail,
    RailItem,
)
from app.db.session import get_session
from app.models import Item
from app.models.enums import Domain
from app.services.drift import compute_drift
from app.services.mood import current_mood
from app.services.recommendations import recommend

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

# Short: this is the home screen, not the per-domain view behind
# GET /recommendations, and every served row is logged to `recommendations`.
RAIL_LENGTH = 8


@router.get("", response_model=DashboardResponse)
async def get_dashboard(
    user_id: Annotated[uuid.UUID, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> DashboardResponse:
    mood = await current_mood(session, user_id)

    rails: list[Rail] = []
    for domain in Domain:
        result = await recommend(session, user_id, domain, limit=RAIL_LENGTH)
        if not result.items:
            # An empty rail is omitted rather than rendered as a blank row. A
            # domain with no catalog yet is a state the client should not have
            # to have an opinion about.
            continue
        rows = await session.scalars(
            select(Item).where(Item.item_id.in_([item.item_id for item in result.items]))
        )
        images = {row.item_id: (row.raw_metadata or {}).get("image_url") for row in rows}
        rails.append(
            Rail(
                domain=domain,
                items=[
                    RailItem(
                        item_id=item.item_id,
                        title=item.title,
                        why=item.why,
                        image_url=images.get(item.item_id),
                        rec_id=item.rec_id,
                    )
                    for item in result.items
                ],
            )
        )

    drift = await compute_drift(session, user_id)
    return DashboardResponse(
        mood_state=MoodStateResponse(
            dominant=mood.dominant,
            confidence=mood.confidence,
            sampled_events=mood.sampled_events,
        ),
        rails=rails,
        drift=DriftResponse(
            changepoint_detected=drift.detected,
            last_changepoint_at=drift.last_changepoint_at,
            active_cluster=drift.active_cluster,
        ),
    )
