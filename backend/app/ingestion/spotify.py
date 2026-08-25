"""The Spotify music source: turn Spotify's API into `CatalogRecord`s (slice 1C).

The second upstream client. Two things distinguish it from TMDB:

  * **Client Credentials auth.** The app POSTs its id+secret (HTTP Basic) to the
    accounts service and gets back a short-lived *app* token. There is no user in
    the loop - catalog ingestion is app-level, and must never depend on a
    user-scoped OAuth token (the kind the web console hands out and which expires
    in an hour with no way to refresh it here).
  * **Genre enrichment.** A Spotify album carries its artists' ids and names but
    not their genres; genres live on the full artist object. So the client pulls a
    page of albums, then batch-fetches those artists to learn their genres - the
    analog of TMDB's genre map. Without it a music record embeds from title, artist
    and year alone, which barely places it in the shared space.

Normalizes to the same `CatalogRecord` as every other source; `upsert_items`
below the boundary is untouched.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.catalog import CatalogRecord, upsert_items
from app.models.enums import Domain

ACCOUNTS_TOKEN_URL = "https://accounts.spotify.com/api/token"
API_BASE_URL = "https://api.spotify.com/v1"

# GET /artists takes up to 50 ids per call.
_ARTISTS_PER_CALL = 50

# Spotify throttles with 429 + Retry-After; one retry turns a transient throttle
# into a pause rather than a failed ingest (mirrors the TMDB client).
_MAX_RETRIES = 1
_DEFAULT_RETRY_AFTER = 1.0


def album_to_record(album: dict[str, Any], artist_genres: dict[str, list[str]]) -> CatalogRecord:
    """Normalize one album into a `CatalogRecord`.

    Pure: `artist_genres` ({artist_id: genres}) is passed in already fetched, so
    this does no I/O and the client can enrich a whole page from one lookup table.
    Genres are unioned across the album's artists and sorted, so the text an
    encoder sees is stable regardless of artist or genre ordering.
    """
    release_date = album.get("release_date") or ""
    year = int(release_date[:4]) if release_date[:4].isdigit() else None
    artist_names = [artist["name"] for artist in album.get("artists", [])]
    genres = sorted(
        {
            genre
            for artist in album.get("artists", [])
            for genre in artist_genres.get(artist["id"], [])
        }
    )

    metadata: dict[str, Any] = {"artists": artist_names, "genres": genres}
    if year is not None:
        metadata["year"] = year

    return CatalogRecord(
        external_id=f"spotify:album:{album['id']}",
        title=album["name"],
        raw_metadata=metadata,
    )


class SpotifyClient:
    """A thin async Spotify client that yields `CatalogRecord`s for the music domain.

    Async context manager so the httpx client always closes. `transport` and
    `sleep` are injectable only so tests run against `httpx.MockTransport` with no
    network and no real waiting.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        # No base_url: this client talks to two hosts (accounts + api), so requests
        # carry absolute URLs. httpx applies base_url only to relative URLs anyway.
        self._client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(10.0))
        self._basic = httpx.BasicAuth(client_id, client_secret)
        self._sleep = sleep
        self._token: str | None = None

    async def __aenter__(self) -> "SpotifyClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _access_token(self) -> str:
        """The app token, fetched once via Client Credentials and cached.

        Cached for the client's lifetime: an ingest is far shorter than the token's
        ~1h validity, so re-fetching per request would be pure waste.
        """
        if self._token is None:
            response = await self._client.post(
                ACCOUNTS_TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=self._basic,
            )
            response.raise_for_status()
            self._token = response.json()["access_token"]
        return self._token

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET an api path with the bearer app token, retrying once on 429."""
        token = await self._access_token()
        url = f"{API_BASE_URL}{path}"
        headers = {"Authorization": f"Bearer {token}"}
        for attempt in range(_MAX_RETRIES + 1):
            response = await self._client.get(url, params=params, headers=headers)
            if response.status_code == 429 and attempt < _MAX_RETRIES:
                retry_after = float(response.headers.get("Retry-After", _DEFAULT_RETRY_AFTER))
                await self._sleep(retry_after)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("retry loop exited without returning")

    async def _artist_genres(self, artist_ids: list[str]) -> dict[str, list[str]]:
        """{artist_id: genres} for every id, batched at 50 per request."""
        genres: dict[str, list[str]] = {}
        for start in range(0, len(artist_ids), _ARTISTS_PER_CALL):
            batch = artist_ids[start : start + _ARTISTS_PER_CALL]
            payload = await self._get("/artists", params={"ids": ",".join(batch)})
            for artist in payload.get("artists", []):
                genres[artist["id"]] = artist.get("genres", [])
        return genres

    async def fetch_new_releases(self, pages: int = 1, limit: int = 20) -> list[CatalogRecord]:
        """Walk up to `pages` of `/browse/new-releases`, then enrich genres.

        Stops early at the reported `total`, so asking for more pages than the
        catalog holds does not request offsets past the end.
        """
        albums: list[dict[str, Any]] = []
        for page in range(pages):
            offset = page * limit
            payload = await self._get(
                "/browse/new-releases", params={"limit": limit, "offset": offset}
            )
            section = payload.get("albums", {})
            albums.extend(section.get("items", []))
            if offset + limit >= section.get("total", 0):
                break

        artist_ids = list({artist["id"] for album in albums for artist in album.get("artists", [])})
        artist_genres = await self._artist_genres(artist_ids)
        return [album_to_record(album, artist_genres) for album in albums]


async def ingest_spotify(
    session: AsyncSession,
    *,
    client_id: str,
    client_secret: str,
    pages: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Fetch new-release albums from Spotify and upsert them. Returns rows written.

    Mirror of `ingest_tmdb`/`ingest_seed_catalog`: routes through `upsert_items`,
    inheriting idempotency and the (domain, external_id) key. `transport` exists
    only for tests.
    """
    async with SpotifyClient(client_id, client_secret, transport=transport) as client:
        records = await client.fetch_new_releases(pages=pages)
    return await upsert_items(session, Domain.MUSIC, records)
