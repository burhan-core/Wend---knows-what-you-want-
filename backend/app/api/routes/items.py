"""GET /api/v1/items/search - backs the manual "log something" flow.

Slice 1B searches the local catalog only. The upstream fallback described in
docs/API_SPEC.md ("falls back to the domain's upstream API, persisting anything
new") arrives with the catalog clients in slice 1C, behind this same signature.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import ItemSearchResponse, ItemSummary
from app.db.session import get_session
from app.models import Item
from app.models.enums import Domain

router = APIRouter(prefix="/items", tags=["items"])

# ILIKE treats these as wildcards. A user typing "%" means the character, not
# "return the entire catalog", so the pattern is escaped and the escape declared.
_LIKE_ESCAPE = "\\"


def _contains_pattern(q: str) -> str:
    escaped = q.replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2)
    for wildcard in ("%", "_"):
        escaped = escaped.replace(wildcard, _LIKE_ESCAPE + wildcard)
    return f"%{escaped}%"


def _summarize(item: Item) -> ItemSummary:
    metadata: dict[str, Any] = item.raw_metadata or {}
    # Upstream payloads are unflattened by design, so read defensively and
    # stringify: TMDB returns a release year as a number, Google Books as a string.
    subtitle = metadata.get("subtitle") or metadata.get("year")
    return ItemSummary(
        item_id=item.item_id,
        domain=item.domain,
        title=item.title,
        subtitle=str(subtitle) if subtitle is not None else None,
        image_url=metadata.get("image_url"),
    )


@router.get("/search", response_model=ItemSearchResponse)
async def search_items(
    session: Annotated[AsyncSession, Depends(get_session)],
    domain: Annotated[Domain, Query()],
    q: Annotated[str, Query(min_length=1)],
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> ItemSearchResponse:
    # `domain` filters rather than ranks: docs/DATA_MODEL.md calls the enum
    # load-bearing, and a picker that offers a book when the user is logging a
    # film would write an event whose domain disagrees with its item.
    rows = await session.scalars(
        select(Item)
        .where(Item.domain == domain)
        .where(Item.title.ilike(_contains_pattern(q), escape=_LIKE_ESCAPE))
        .order_by(Item.title)
        .limit(limit)
    )
    return ItemSearchResponse(items=[_summarize(item) for item in rows])
