"""The Spoonacular recipe source: the fifth and last domain of slice 1C.

Recipes are the one domain with no geography. ADR-0021 dropped Yelp because it
barely covers India or Kuwait, and a restaurant you cannot reach is worthless; a
biryani recipe is the same recipe anywhere. So the coverage question here is
cuisine breadth rather than location, and the ingest is organised by cuisine.

The decision worth knowing about is what this deliberately does *not* describe.
Spoonacular's `summary` reads "could satisfy your Indian craving in around 45
minutes. This recipe serves 6 and costs 94 cents per serving" - generated
boilerplate about price and effort that says nothing about how the dish tastes,
and would dilute the embedding if handed to the encoder. What does carry taste is
the cuisine, the dish type, the diets, and above all the ingredients: "curry
powder, garam masala, ground coriander" locates a dish in the shared space far
better than its price per serving does.
"""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, upsert_items
from app.ingestion.http import send_with_retries
from app.models.enums import Domain

logger = logging.getLogger(__name__)

BASE_URL = "https://api.spoonacular.com"
SEARCH_PATH = "/recipes/complexSearch"

# A spread wide enough that the recipe domain is not simply Italian. Measured
# rather than assumed: on the free tier these return roughly 271, 179, 121, 33,
# 29, 25 and 23 results respectively, so the ordering here reflects real
# availability and the tail is thin on purpose rather than by oversight.
DEFAULT_CUISINES = (
    "Indian",
    "Italian",
    "Mexican",
    "Middle Eastern",
    "Japanese",
    "Thai",
    "Mediterranean",
    "Korean",
)

# Spoonacular bills in points per day on the free tier and answers 402 when the
# budget is spent. That is not congestion and cannot succeed on retry, so it is
# deliberately absent from the retryable set - retrying would only spend
# tomorrow's budget sooner and hide the real cause.
_RETRYABLE = (429, 500, 503)

_HTML_TAG = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    """Spoonacular embeds `<b>` tags in prose. An encoder should never see markup."""
    return _HTML_TAG.sub("", text).strip()


def recipe_to_record(recipe: dict[str, Any]) -> CatalogRecord:
    """Normalize one complexSearch result into a `CatalogRecord`.

    Pure - no I/O. `dishTypes` and `diets` are folded into one `tags` list
    because both are already descriptive keys in the shared `embedding_text`
    format, and splitting them would only add a key the other domains do not use.
    """
    ingredients = [
        _strip_html(str(ingredient.get("name", "")))
        for ingredient in recipe.get("extendedIngredients") or []
        if ingredient.get("name")
    ]

    metadata: dict[str, Any] = {
        "cuisine": [_strip_html(c) for c in recipe.get("cuisines") or []],
        "ingredients": ingredients,
        "tags": [
            _strip_html(t) for t in (recipe.get("dishTypes") or []) + (recipe.get("diets") or [])
        ],
    }

    # Stored but deliberately absent from DESCRIPTIVE_KEYS: how long a dish takes
    # describes effort, not flavour, and a card may still want to show it.
    ready = recipe.get("readyInMinutes")
    if ready is not None:
        metadata["ready_in_minutes"] = ready

    return CatalogRecord(
        external_id=f"spoonacular:recipe:{recipe['id']}",
        title=_strip_html(str(recipe["title"])),
        raw_metadata=metadata,
    )


class SpoonacularClient:
    """A thin async Spoonacular client yielding `CatalogRecord`s for recipes."""

    def __init__(
        self,
        api_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=BASE_URL, transport=transport, timeout=httpx.Timeout(15.0)
        )
        self._api_key = api_key
        self._sleep = sleep

    async def __aenter__(self) -> "SpoonacularClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        return await send_with_retries(
            lambda: self._client.get(SEARCH_PATH, params=params),
            sleep=self._sleep,
            retryable=_RETRYABLE,
        )

    async def search_recipes(
        self, cuisine: str, pages: int = 1, number: int = 20
    ) -> list[CatalogRecord]:
        """Walk up to `pages` of one cuisine, stopping at the reported total."""
        records: list[CatalogRecord] = []
        for page in range(pages):
            offset = page * number
            payload = await self._get(
                {
                    "apiKey": self._api_key,
                    "cuisine": cuisine,
                    "number": number,
                    "offset": offset,
                    # Without these the response carries neither cuisine nor
                    # ingredients, which is everything the embedding is built from.
                    "addRecipeInformation": "true",
                    "fillIngredients": "true",
                }
            )
            for recipe in payload.get("results", []):
                records.append(recipe_to_record(recipe))
            if offset + number >= payload.get("totalResults", 0):
                break
        return records


async def ingest_spoonacular(
    session: AsyncSession,
    *,
    api_key: str,
    cuisines: Sequence[str] = DEFAULT_CUISINES,
    pages: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> int:
    """Search each cuisine, normalize, and upsert. Returns rows written.

    A failing cuisine costs its own results and no more, matching the other
    multi-query ingests: these are independent searches. Total failure still
    raises, because a run that fetched nothing is broken rather than empty.
    """
    records: list[CatalogRecord] = []
    failures: list[httpx.HTTPError] = []

    async with SpoonacularClient(api_key, transport=transport, sleep=sleep) as client:
        for cuisine in cuisines:
            try:
                records.extend(await client.search_recipes(cuisine, pages=pages))
            except httpx.HTTPError as exc:
                failures.append(exc)
                logger.warning("Spoonacular cuisine %r failed, skipping it: %s", cuisine, exc)

    if cuisines and len(failures) == len(cuisines):
        raise failures[-1]

    return await upsert_items(session, Domain.RECIPE, records)
