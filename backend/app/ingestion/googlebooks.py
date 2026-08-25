"""The Google Books source: turn Google Books into `CatalogRecord`s (slice 1C).

The books domain, and the simplest client so far: one GET per page, the key as a
query parameter, no token exchange and no enrichment call. A volume already carries
its own description and categories.

Books are the richest domain for the shared encoder. Films have synopses and music
has only genre tags, but a book volume carries several hundred characters of real
prose about what it is *about* - which is exactly the signal ADR-0004's cross-domain
space needs to put a novel near a film on the same theme.

The awkward parts are shape rather than policy: nearly every `volumeInfo` field is
optional, `publishedDate` precision varies, and `subject:` queries return the bare
subject as the only category - so genre breadth comes from the query set below, not
from the response.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, upsert_items
from app.models.enums import Domain

BASE_URL = "https://www.googleapis.com/books/v1"

# Genre breadth has to come from the queries, because a `subject:` search echoes the
# subject back as the only category. A spread of subjects keeps the books domain from
# collapsing into one shelf.
DEFAULT_QUERIES = (
    "subject:fiction",
    "subject:science",
    "subject:history",
    "subject:biography",
    "subject:philosophy",
    "subject:poetry",
    "subject:psychology",
    "subject:travel",
)

_MAX_RETRIES = 1
_DEFAULT_RETRY_AFTER = 1.0
_RETRYABLE = (429, 503)


def volume_to_record(volume: dict[str, Any]) -> CatalogRecord:
    """Normalize one volume into a `CatalogRecord`.

    Pure - no I/O. Every `volumeInfo` field except the title is treated as optional,
    because in the live catalog most of them genuinely are.
    """
    info = volume.get("volumeInfo", {})

    # A non-fiction subtitle usually carries the actual subject matter ("Sapiens"
    # says little; "A Brief History of Humankind" says what the book is), so it
    # belongs in the title the encoder reads.
    title = info.get("title", "")
    subtitle = info.get("subtitle")
    if subtitle:
        title = f"{title}: {subtitle}"

    published = info.get("publishedDate") or ""
    year = int(published[:4]) if published[:4].isdigit() else None

    identifiers = {
        identifier.get("type"): identifier.get("identifier")
        for identifier in info.get("industryIdentifiers", [])
    }

    metadata: dict[str, Any] = {
        "authors": list(info.get("authors", [])),
        "genres": list(info.get("categories", [])),
        "description": info.get("description", ""),
    }
    if year is not None:
        metadata["year"] = year
    # The stable cross-catalog book identifier, worth keeping for later de-duplication
    # against any other book source. Library ids are not ISBNs and are ignored.
    isbn = identifiers.get("ISBN_13") or identifiers.get("ISBN_10")
    if isbn:
        metadata["isbn"] = isbn

    return CatalogRecord(
        external_id=f"googlebooks:volume:{volume['id']}",
        title=title,
        raw_metadata=metadata,
    )


class GoogleBooksClient:
    """A thin async Google Books client yielding `CatalogRecord`s for books."""

    def __init__(
        self,
        api_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            params={"key": api_key},
            transport=transport,
            timeout=httpx.Timeout(15.0),
        )
        self._sleep = sleep

    async def __aenter__(self) -> "GoogleBooksClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(_MAX_RETRIES + 1):
            response = await self._client.get(path, params=params)
            if response.status_code in _RETRYABLE and attempt < _MAX_RETRIES:
                retry_after = float(response.headers.get("Retry-After", _DEFAULT_RETRY_AFTER))
                await self._sleep(retry_after)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("retry loop exited without returning")

    async def search_volumes(
        self, query: str, pages: int = 1, limit: int = 20
    ) -> list[CatalogRecord]:
        """Walk up to `pages` of a volume search, paging by `startIndex`.

        Stops at the reported total *or* on the first empty page: Google reports
        `totalItems` as an approximation and will hand back a short or empty page
        before reaching it, so trusting the count alone would spin.
        """
        records: list[CatalogRecord] = []
        for page in range(pages):
            start = page * limit
            payload = await self._get(
                "/volumes", {"q": query, "startIndex": start, "maxResults": limit}
            )
            items = payload.get("items", [])
            if not items:
                break
            records.extend(volume_to_record(volume) for volume in items)
            if start + limit >= payload.get("totalItems", 0):
                break
        return records


async def ingest_google_books(
    session: AsyncSession,
    *,
    api_key: str,
    queries: Sequence[str] = DEFAULT_QUERIES,
    pages: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> int:
    """Search each query, normalize, and upsert every result. Returns rows written."""
    records: list[CatalogRecord] = []
    async with GoogleBooksClient(api_key, transport=transport, sleep=sleep) as client:
        for query in queries:
            records.extend(await client.search_volumes(query, pages=pages))
    return await upsert_items(session, Domain.BOOK, records)
