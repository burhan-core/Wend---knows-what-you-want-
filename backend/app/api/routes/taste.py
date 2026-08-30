"""GET /api/v1/taste/drift - the trajectory behind the drift panel."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.api.schemas import (
    DriftChangepointResponse,
    DriftPointResponse,
    TasteDriftResponse,
)
from app.db.session import get_session
from app.services.drift import compute_drift

router = APIRouter(prefix="/taste", tags=["taste"])


@router.get("/drift", response_model=TasteDriftResponse)
async def get_taste_drift(
    user_id: Annotated[uuid.UUID, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> TasteDriftResponse:
    drift = await compute_drift(session, user_id)
    return TasteDriftResponse(
        projection=drift.projection,
        points=[
            DriftPointResponse(t=p.t, x=p.x, y=p.y, is_changepoint=p.is_changepoint)
            for p in drift.points
        ],
        changepoints=[
            DriftChangepointResponse(t=c.t, probability=c.probability, summary=c.summary)
            for c in drift.changepoints
        ],
    )
