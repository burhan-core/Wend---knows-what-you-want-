"""The Google Places source: restaurants, with the reviews that make them placeable.

The restaurants domain (slice 1C). Chosen over Yelp and OpenStreetMap because it is
the only source that covers small Indian towns and Kuwait *and* returns review text -
see ADR-0021 for the measurements behind that.

Why reviews matter here more than anywhere else: a film has a synopsis and a book has
a description, but a restaurant has neither. Its name and category say what it *is*
("Bombay Hotel", `indian_restaurant`) and nothing at all about what it is *like*. What
visitors wrote is the only real taste signal, so it goes into the embedding text -
capped at `MAX_REVIEWS` reviews of `REVIEW_CHAR_CAP` characters, because unbounded
review prose would fill the encoder's window and crowd out every other field.

Three ways this client differs from the others:

  * **POST with a mandatory field mask.** `places:searchText` requires an
    `X-Goog-FieldMask` header naming every field wanted; it governs the response shape
    and the billing tier both.
  * **Token pagination**, not offsets: responses carry an opaque `nextPageToken`.
  * **Content is refreshed, not archived.** Google's terms allow storing `place.id`
    indefinitely but not the rest of the content beyond 30 days, so this ingest is
    designed to be re-run on a schedule; `upsert_items` updates in place (ADR-0021).
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, upsert_items
from app.models.enums import Domain

BASE_URL = "https://places.googleapis.com"
SEARCH_TEXT_PATH = "/v1/places:searchText"

# Requested explicitly because Places bills by field mask: ask for what is described
# to the encoder plus the few identifiers worth storing, and nothing else.
FIELD_MASK = ",".join(
    (
        "places.id",
        "places.displayName",
        "places.formattedAddress",
        "places.types",
        "places.primaryType",
        "places.rating",
        "places.userRatingCount",
        "places.priceLevel",
        "places.editorialSummary",
        "places.reviews",
        "nextPageToken",
    )
)

# Enough voices to characterize a place, short enough that the encoder still sees the
# other fields. Both are priors, not measurements - tunable once retrieval quality on
# the restaurant rail can actually be scored.
MAX_REVIEWS = 3
REVIEW_CHAR_CAP = 400

# Google returns these on essentially every business, so they carry no taste signal and
# would make unrelated places look similar in a semantic space.
_STRUCTURAL_TYPES = frozenset(
    {
        "restaurant",
        "food",
        "point_of_interest",
        "establishment",
        "store",
        "food_store",
    }
)

# Sensible starting locations for this deployment: a spread of Indian towns and
# Kuwait, including deliberately small ones. Overridable per run.
DEFAULT_LOCATIONS = (
    "Ponnani, Kerala, India",
    "Thrissur, Kerala, India",
    "Kochi, Kerala, India",
    "Kuwait City, Kuwait",
    "Jahra, Kuwait",
    "Salmiya, Kuwait",
)

_MAX_RETRIES = 1
_DEFAULT_RETRY_AFTER = 1.0
_RETRYABLE = (429, 503)


def _review_text(review: dict[str, Any]) -> str:
    """One review's text, preferring the translation and falling back to the original.

    Non-English reviews arrive with a translation in `text` and the source text in
    `originalText`; a rating-only review has neither and yields "".
    """
    for key in ("text", "originalText"):
        block = review.get(key)
        if isinstance(block, dict) and block.get("text"):
            return str(block["text"])
    return ""


def place_to_record(place: dict[str, Any]) -> CatalogRecord:
    """Normalize one place into a `CatalogRecord`. Pure - no I/O."""
    cuisine = [
        # "indian_restaurant" -> "indian"; a bare "cafe" or "bakery" stays as it is.
        venue_type[: -len("_restaurant")] if venue_type.endswith("_restaurant") else venue_type
        for venue_type in place.get("types", [])
        if venue_type not in _STRUCTURAL_TYPES
    ]

    reviews: list[str] = []
    for review in place.get("reviews", []):
        text = _review_text(review).strip()
        if text:
            reviews.append(text[:REVIEW_CHAR_CAP])
        if len(reviews) == MAX_REVIEWS:
            break

    metadata: dict[str, Any] = {
        "cuisine": cuisine,
        "description": (place.get("editorialSummary") or {}).get("text", ""),
        "reviews": reviews,
        # Stored but deliberately absent from DESCRIPTIVE_KEYS: an address identifies
        # a place, a rating scores it. Neither is a taste.
        "address": place.get("formattedAddress", ""),
    }
    if place.get("rating") is not None:
        metadata["rating"] = place["rating"]
    if place.get("userRatingCount") is not None:
        metadata["rating_count"] = place["userRatingCount"]
    price_level = place.get("priceLevel")
    if price_level:
        metadata["price_level"] = price_level.removeprefix("PRICE_LEVEL_").lower()

    return CatalogRecord(
        external_id=f"googleplaces:place:{place['id']}",
        title=(place.get("displayName") or {}).get("text", ""),
        raw_metadata=metadata,
    )


class GooglePlacesClient:
    """A thin async Places (New) client yielding `CatalogRecord`s for restaurants."""

    def __init__(
        self,
        api_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": api_key,
                "X-Goog-FieldMask": FIELD_MASK,
            },
            transport=transport,
            timeout=httpx.Timeout(20.0),
        )
        self._sleep = sleep

    async def __aenter__(self) -> "GooglePlacesClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(_MAX_RETRIES + 1):
            response = await self._client.post(path, json=body)
            if response.status_code in _RETRYABLE and attempt < _MAX_RETRIES:
                retry_after = float(response.headers.get("Retry-After", _DEFAULT_RETRY_AFTER))
                await self._sleep(retry_after)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("retry loop exited without returning")

    async def search_places(
        self, query: str, pages: int = 1, page_size: int = 20
    ) -> list[CatalogRecord]:
        """Walk up to `pages` of a text search, threading Google's `nextPageToken`."""
        records: list[CatalogRecord] = []
        token: str | None = None
        for _ in range(pages):
            body: dict[str, Any] = {"textQuery": query, "pageSize": page_size}
            if token:
                body["pageToken"] = token
            payload = await self._post(SEARCH_TEXT_PATH, body)
            records.extend(place_to_record(place) for place in payload.get("places", []))
            token = payload.get("nextPageToken")
            if not token:
                break
        return records


async def ingest_google_places(
    session: AsyncSession,
    *,
    api_key: str,
    locations: Sequence[str] = DEFAULT_LOCATIONS,
    pages: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> int:
    """Search restaurants in each location, normalize, and upsert. Returns rows written.

    Re-running is the intended refresh path, not an accident: `upsert_items` updates in
    place, which is what keeps stored Places content inside Google's 30-day window.
    """
    records: list[CatalogRecord] = []
    async with GooglePlacesClient(api_key, transport=transport, sleep=sleep) as client:
        for location in locations:
            records.extend(await client.search_places(f"restaurants in {location}", pages=pages))
    return await upsert_items(session, Domain.RESTAURANT, records)
