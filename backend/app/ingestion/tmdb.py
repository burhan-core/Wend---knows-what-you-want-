"""The TMDB films source: turn TMDB's API into `CatalogRecord`s (slice 1C).

This is the first of the four upstream clients ADR-0013 deferred behind
credentials. It owns exactly one thing - "how do I talk to TMDB" - and normalizes
to the same `CatalogRecord` the seed catalog produces, so everything below the
boundary (upsert, embedding, retrieval, ranking) is unchanged by its arrival.

Auth is the v4 Read Access Token sent as `Authorization: Bearer <token>`, which is
what themoviedb.org issues under Settings -> API as the "API Read Access Token".
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, upsert_items
from app.models.enums import Domain

BASE_URL = "https://api.themoviedb.org/3"

# TMDB is generous (dozens of req/s) but does throttle with 429 + Retry-After.
# A single retry turns a transient throttle into a pause instead of a failed
# ingest; anything past that is a real problem worth surfacing.
_MAX_RETRIES = 1
_DEFAULT_RETRY_AFTER = 1.0


def movie_to_record(movie: dict[str, Any], genre_map: dict[int, str]) -> CatalogRecord:
    """Normalize one `/movie/popular` result into a `CatalogRecord`.

    Pure by design (no I/O): the genre map is passed in, already fetched, so this
    is trivially unit-testable and the client can reuse one map across every page.

    raw_metadata carries only what an encoder can use - year, genre *names*,
    overview - plus a few faithful upstream fields. Ids, image paths and
    popularity scores are deliberately left out of the descriptive keys
    (see DESCRIPTIVE_KEYS in catalog.py); they are noise in a semantic space.
    """
    release_date = movie.get("release_date") or ""
    year = int(release_date[:4]) if release_date[:4].isdigit() else None
    genres = [genre_map[gid] for gid in movie.get("genre_ids", []) if gid in genre_map]

    metadata: dict[str, Any] = {
        "overview": movie.get("overview", ""),
        "genres": genres,
        "original_language": movie.get("original_language"),
        "tmdb_id": movie["id"],
    }
    if year is not None:
        metadata["year"] = year

    return CatalogRecord(
        external_id=f"tmdb:movie:{movie['id']}",
        title=movie["title"],
        raw_metadata=metadata,
    )


class TmdbClient:
    """A thin async TMDB client that yields `CatalogRecord`s.

    Use as an async context manager so the underlying httpx client is always
    closed. `transport` and `sleep` are injectable purely so the tests can run
    against `httpx.MockTransport` with no network and no real waiting.
    """

    def __init__(
        self,
        token: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"Authorization": f"Bearer {token}", "accept": "application/json"},
            transport=transport,
            timeout=httpx.Timeout(10.0),
        )
        self._sleep = sleep
        self._genre_map: dict[int, str] | None = None

    async def __aenter__(self) -> "TmdbClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET `path`, retrying once on a 429 and raising on any other 4xx/5xx."""
        for attempt in range(_MAX_RETRIES + 1):
            response = await self._client.get(path, params=params)
            if response.status_code == 429 and attempt < _MAX_RETRIES:
                retry_after = float(response.headers.get("Retry-After", _DEFAULT_RETRY_AFTER))
                await self._sleep(retry_after)
                continue
            response.raise_for_status()
            return response.json()
        # Unreachable: the loop either returns JSON or raises. Present so the type
        # checker sees every path returns, and as a tripwire if the bounds change.
        raise RuntimeError("retry loop exited without returning")

    async def genre_map(self) -> dict[int, str]:
        """`{genre_id: name}`, fetched once and cached for the client's lifetime."""
        if self._genre_map is None:
            payload = await self._get("/genre/movie/list")
            self._genre_map = {g["id"]: g["name"] for g in payload.get("genres", [])}
        return self._genre_map

    async def fetch_popular_movies(self, pages: int = 1) -> list[CatalogRecord]:
        """Walk up to `pages` of `/movie/popular`, newest-popularity first.

        Stops early at TMDB's reported `total_pages`, so asking for more pages than
        exist does not spend requests on pages the API would reject.
        """
        genres = await self.genre_map()
        records: list[CatalogRecord] = []
        for page in range(1, pages + 1):
            payload = await self._get("/movie/popular", params={"page": page})
            for movie in payload.get("results", []):
                records.append(movie_to_record(movie, genres))
            if page >= payload.get("total_pages", page):
                break
        return records


async def ingest_tmdb(
    session: AsyncSession,
    *,
    token: str,
    pages: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Fetch popular films from TMDB and upsert them. Returns rows written.

    The mirror of `ingest_seed_catalog`: it routes through `upsert_items`, so it
    is idempotent and keyed on (domain, external_id) without reimplementing any of
    that. `transport` exists only so tests can drive it without the network.
    """
    async with TmdbClient(token=token, transport=transport) as client:
        records = await client.fetch_popular_movies(pages=pages)
    return await upsert_items(session, Domain.MOVIE, records)
