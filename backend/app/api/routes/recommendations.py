"""GET /api/v1/recommendations and its feedback endpoint."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    RecommendationsResponse,
    RecommendedItem,
)
from app.db.session import get_session
from app.models.enums import Domain
from app.services.recommendations import (
    MAX_LIMIT,
    FeedbackAlreadyRecorded,
    recommend,
    record_feedback,
)

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.get("", response_model=RecommendationsResponse)
async def get_recommendations(
    user_id: Annotated[uuid.UUID, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_session)],
    domain: Annotated[Domain, Query()],
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 20,
) -> RecommendationsResponse:
    result = await recommend(session, user_id, domain, limit=limit)
    return RecommendationsResponse(
        domain=result.domain,
        model_version=result.model_version,
        items=[
            RecommendedItem(
                rec_id=item.rec_id,
                item_id=item.item_id,
                title=item.title,
                score=item.score,
                rank=item.rank,
                why=item.why,
            )
            for item in result.items
        ],
    )


@router.post("/{rec_id}/feedback", response_model=FeedbackResponse)
async def post_feedback(
    rec_id: uuid.UUID,
    payload: FeedbackRequest,
    user_id: Annotated[uuid.UUID, Depends(get_current_user)],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> FeedbackResponse:
    try:
        row = await record_feedback(session, user_id, rec_id, payload.feedback)
    except FeedbackAlreadyRecorded:
        # 409 rather than overwriting: a second reward for one impression would
        # double-count in the bandit, and silently accepting it hides a client bug.
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Feedback already recorded for this recommendation"
        ) from None
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown rec_id")
    return FeedbackResponse(rec_id=row.rec_id, feedback=row.feedback)
