"""The MusicBrainz music source: turn MusicBrainz into `CatalogRecord`s (slice 1C).

The music domain's source. Spotify was built first but its Web API now requires the
app owner to hold a Premium subscription (ADR-0019), which is the wrong dependency
for catalog ingestion; MusicBrainz is free, open and unauthenticated. It normalizes
to the same `CatalogRecord` as every other source, so nothing below the boundary
changes.

Two constraints shape the client, and both come straight from MusicBrainz's terms:

  * **A descriptive User-Agent is mandatory.** Requests without one identifying the
    application (and ideally a contact) are blocked. It is set on every request.
  * **One request per second** for anonymous callers; exceeding it earns a 503. The
    client paces itself between requests and, when a 503 comes anyway, retries with
    exponentially growing gaps rather than giving up - a transient 503 on one request
    should not kill an entire ingest.

Unlike Spotify, genres need no enrichment call: a release-group search result already
carries folksonomy `tags`, which the normalizer orders by count and uses as genres.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, upsert_items
from app.ingestion.http import send_with_retries
from app.models.enums import Domain

logger = logging.getLogger(__name__)

BASE_URL = "https://musicbrainz.org/ws/2"

# A reasonable default catalog seed: a spread of genres, so the music domain is not
# skewed toward any one style. Overridable by the ingest caller.
DEFAULT_QUERIES = (
    "tag:jazz AND primarytype:album",
    "tag:rock AND primarytype:album",
    "tag:electronic AND primarytype:album",
    "tag:folk AND primarytype:album",
    "tag:hip-hop AND primarytype:album",
    "tag:classical AND primarytype:album",
    "tag:soul AND primarytype:album",
    "tag:ambient AND primarytype:album",
)

# MusicBrainz answers 503 when the one-request-per-second limit is exceeded, and it
# does so unpredictably under load rather than only after a burst. That is what first
# exposed the shared retry policy as too thin - see app/ingestion/http.py.


def release_group_to_record(release_group: dict[str, Any]) -> CatalogRecord:
    """Normalize one release-group search result into a `CatalogRecord`.

    Pure - no I/O. Tags are ordered by count (most-agreed first) then name, so the
    text an encoder sees is deterministic and a refresh does not needlessly
    re-embed an item whose tags came back in a different order.
    """
    first_release = release_group.get("first-release-date") or ""
    year = int(first_release[:4]) if first_release[:4].isdigit() else None
    artists = [
        credit["name"]
        for credit in release_group.get("artist-credit", [])
        if isinstance(credit, dict) and "name" in credit
    ]
    tags = release_group.get("tags") or []
    genres = [
        tag["name"]
        for tag in sorted(tags, key=lambda t: (-t.get("count", 0), t.get("name", "")))
        if tag.get("name")
    ]

    metadata: dict[str, Any] = {"artists": artists, "genres": genres}
    if year is not None:
        metadata["year"] = year

    return CatalogRecord(
        external_id=f"musicbrainz:release-group:{release_group['id']}",
        title=release_group["title"],
        raw_metadata=metadata,
    )


class MusicBrainzClient:
    """A thin async MusicBrainz client that yields `CatalogRecord`s for music.

    Async context manager so the httpx client always closes. `transport`, `sleep`
    and `rate_limit_seconds` are injectable so tests run against
    `httpx.MockTransport` with no network and no real waiting.
    """

    def __init__(
        self,
        user_agent: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rate_limit_seconds: float = 1.0,
    ) -> None:
        if not user_agent.strip():
            # A generic or empty User-Agent is refused by MusicBrainz, so failing
            # here - at construction - is far clearer than a 403 at request time.
            raise ValueError("MusicBrainz requires a descriptive User-Agent")
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"User-Agent": user_agent},
            params={"fmt": "json"},
            transport=transport,
            timeout=httpx.Timeout(15.0),
        )
        self._sleep = sleep
        self._rate_limit_seconds = rate_limit_seconds
        self._made_a_request = False

    async def __aenter__(self) -> "MusicBrainzClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET `path`, honoring the 1 req/s pace and backing off once on 503."""
        # Space requests out, but do not pay the interval before the very first one.
        if self._made_a_request:
            await self._sleep(self._rate_limit_seconds)
        self._made_a_request = True

        return await send_with_retries(
            lambda: self._client.get(path, params=params),
            sleep=self._sleep,
            # The backoff curve starts from this client's own pacing interval, so a
            # source permitting one request per second does not retry faster than
            # that even on its first back-off.
            base_delay=self._rate_limit_seconds,
        )

    async def search_release_groups(
        self, query: str, pages: int = 1, limit: int = 25
    ) -> list[CatalogRecord]:
        """Walk up to `pages` of a release-group search, stopping at the total count.

        `query` is a Lucene query as MusicBrainz expects it, e.g.
        `tag:jazz AND primarytype:album`.
        """
        records: list[CatalogRecord] = []
        for page in range(pages):
            offset = page * limit
            payload = await self._get(
                "/release-group", {"query": query, "limit": limit, "offset": offset}
            )
            for group in payload.get("release-groups", []):
                records.append(release_group_to_record(group))
            if offset + limit >= payload.get("count", 0):
                break
        return records


async def ingest_musicbrainz(
    session: AsyncSession,
    *,
    user_agent: str,
    queries: Sequence[str] = DEFAULT_QUERIES,
    pages: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> int:
    """Search each query, normalize, and upsert every result. Returns rows written.

    Mirror of the other sources' runners: it routes through `upsert_items`, so it is
    idempotent and keyed on (domain, external_id). One client is reused across all
    queries so the rate-limit pacing spans the whole ingest, not just each query.
    `transport`/`sleep` exist only for tests.

    A failing query costs its own results and no more, for the same reason as the
    Google Books ingest: these are independent searches, and MusicBrainz sheds load
    with a 503 on individual requests. Total failure still raises - a run that
    fetched nothing is broken, not an empty catalog.
    """
    records: list[CatalogRecord] = []
    failures: list[httpx.HTTPError] = []

    async with MusicBrainzClient(user_agent, transport=transport, sleep=sleep) as client:
        for query in queries:
            try:
                records.extend(await client.search_release_groups(query, pages=pages))
            except httpx.HTTPError as exc:
                failures.append(exc)
                logger.warning("MusicBrainz query %r failed, skipping it: %s", query, exc)

    if queries and len(failures) == len(queries):
        raise failures[-1]

    return await upsert_items(session, Domain.MUSIC, records)
