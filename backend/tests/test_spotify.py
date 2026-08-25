"""The Spotify music source (slice 1C).

Like the TMDB client, its whole job is to produce the same `CatalogRecord` every
other source does, so nothing below the boundary knows music now comes from an
API. Two things make it more involved than TMDB:

  * Auth is the *Client Credentials* flow - the app exchanges its client id and
    secret for a short-lived app token, with no user in the loop. A user-scoped
    OAuth token (the kind the Spotify console hands out) is deliberately NOT what
    this uses; catalog ingestion is app-level and must not depend on a person.
  * Genres live on the *artist*, not the album, so the client batch-fetches the
    artists of the albums it pulled - the analog of TMDB's genre map.

Exercised against `httpx.MockTransport`, routing on host so the accounts token
endpoint and the api data endpoints are both stubbed. No network, no key.
"""

import base64

import httpx
import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.spotify import SpotifyClient, album_to_record, ingest_spotify
from app.models import Item
from app.models.enums import Domain

# A real-shaped album from GET /browse/new-releases. Note: the embedded artist
# objects carry id + name but NOT genres - that is the whole reason for enrichment.
KID_A = {
    "id": "6GjwtEZcfenmOf6l18N7T7",
    "name": "Kid A",
    "release_date": "2000-10-02",
    "artists": [{"id": "4Z8W4fKeB5YxbusRsdQVPb", "name": "Radiohead"}],
}

# {artist_id: genres}, as GET /artists returns them.
ARTIST_GENRES = {"4Z8W4fKeB5YxbusRsdQVPb": ["art rock", "alternative rock", "oxford indie"]}


class TestNormalization:
    """album_to_record is pure: an album dict plus an {artist_id: genres} map in,
    a CatalogRecord out. No I/O, so it needs no transport."""

    def test_external_id_namespaces_source_and_domain(self):
        assert (
            album_to_record(KID_A, ARTIST_GENRES).external_id
            == "spotify:album:6GjwtEZcfenmOf6l18N7T7"
        )

    def test_carries_the_album_title(self):
        assert album_to_record(KID_A, ARTIST_GENRES).title == "Kid A"

    def test_lists_the_artists_by_name(self):
        assert album_to_record(KID_A, ARTIST_GENRES).raw_metadata["artists"] == ["Radiohead"]

    def test_extracts_the_release_year(self):
        assert album_to_record(KID_A, ARTIST_GENRES).raw_metadata["year"] == 2000

    def test_enriches_genres_from_the_artist(self):
        """Albums carry no genres; the artist does. Without this the record would
        embed from title + name + year alone, which barely places it in the space."""
        assert album_to_record(KID_A, ARTIST_GENRES).raw_metadata["genres"] == [
            "alternative rock",
            "art rock",
            "oxford indie",
        ]

    def test_dedupes_genres_across_multiple_artists(self):
        album = {
            **KID_A,
            "artists": [{"id": "a", "name": "X"}, {"id": "b", "name": "Y"}],
        }
        genres = {"a": ["ambient", "electronic"], "b": ["electronic", "idm"]}
        assert album_to_record(album, genres).raw_metadata["genres"] == [
            "ambient",
            "electronic",
            "idm",
        ]

    def test_a_year_only_release_date_still_yields_a_year(self):
        """Spotify precision varies: some albums date to just "1998"."""
        assert (
            album_to_record({**KID_A, "release_date": "1998"}, ARTIST_GENRES).raw_metadata["year"]
            == 1998
        )

    def test_a_missing_release_date_yields_no_year(self):
        assert (
            album_to_record({**KID_A, "release_date": ""}, ARTIST_GENRES).raw_metadata.get("year")
            is None
        )

    def test_an_artist_with_no_known_genres_does_not_crash(self):
        record = album_to_record(KID_A, {})
        assert record.raw_metadata["genres"] == []

    def test_produces_substantive_embedding_text_when_genres_are_present(self):
        text = embedding_text(Domain.MUSIC, album_to_record(KID_A, ARTIST_GENRES))
        assert "art rock" in text
        assert "Radiohead" in text


ACCOUNTS_HOST = "accounts.spotify.com"
API_HOST = "api.spotify.com"


def _token_response():
    return httpx.Response(
        200, json={"access_token": "app-token-xyz", "token_type": "Bearer", "expires_in": 3600}
    )


def _new_releases_response(albums, *, total=None, limit=20, offset=0):
    total = total if total is not None else len(albums)
    return httpx.Response(
        200,
        json={"albums": {"items": albums, "total": total, "limit": limit, "offset": offset}},
    )


def _artists_response(genres_by_id):
    return httpx.Response(
        200,
        json={"artists": [{"id": aid, "genres": g} for aid, g in genres_by_id.items()]},
    )


def _transport(handler):
    return httpx.MockTransport(handler)


class TestClient:
    def _default_handler(self, seen=None):
        def handle(request: httpx.Request) -> httpx.Response:
            if seen is not None:
                seen.append(request)
            host, path = request.url.host, request.url.path
            if host == ACCOUNTS_HOST and path == "/api/token":
                return _token_response()
            if host == API_HOST and path == "/v1/browse/new-releases":
                return _new_releases_response([KID_A])
            if host == API_HOST and path == "/v1/artists":
                return _artists_response(ARTIST_GENRES)
            raise AssertionError(f"unexpected {host}{path}")

        return handle

    async def test_fetches_normalizes_and_enriches(self):
        async with SpotifyClient(
            "id", "secret", transport=_transport(self._default_handler())
        ) as c:
            records = await c.fetch_new_releases(pages=1)
        assert [r.title for r in records] == ["Kid A"]
        assert records[0].raw_metadata["genres"] == ["alternative rock", "art rock", "oxford indie"]

    async def test_obtains_an_app_token_with_client_credentials(self):
        seen = []
        async with SpotifyClient(
            "my-id", "my-secret", transport=_transport(self._default_handler(seen))
        ) as c:
            await c.fetch_new_releases(pages=1)

        token_calls = [r for r in seen if r.url.host == ACCOUNTS_HOST]
        assert token_calls, "no token request was made"
        req = token_calls[0]
        assert req.method == "POST"
        expected = base64.b64encode(b"my-id:my-secret").decode()
        assert req.headers["authorization"] == f"Basic {expected}"
        assert b"grant_type=client_credentials" in req.content

    async def test_calls_the_api_with_the_bearer_app_token(self):
        seen = []
        async with SpotifyClient(
            "id", "secret", transport=_transport(self._default_handler(seen))
        ) as c:
            await c.fetch_new_releases(pages=1)
        api_calls = [r for r in seen if r.url.host == API_HOST]
        assert api_calls and all(
            r.headers["authorization"] == "Bearer app-token-xyz" for r in api_calls
        )

    async def test_requests_the_token_only_once(self):
        seen = []
        async with SpotifyClient(
            "id", "secret", transport=_transport(self._default_handler(seen))
        ) as c:
            await c.fetch_new_releases(pages=1)
            await c.fetch_new_releases(pages=1)
        token_calls = [r for r in seen if r.url.host == ACCOUNTS_HOST]
        assert len(token_calls) == 1

    async def test_walks_multiple_pages_by_offset(self):
        offsets = []

        def handle(request: httpx.Request) -> httpx.Response:
            host, path = request.url.host, request.url.path
            if host == ACCOUNTS_HOST:
                return _token_response()
            if path == "/v1/browse/new-releases":
                offset = int(request.url.params["offset"])
                offsets.append(offset)
                album = {**KID_A, "id": f"al{offset}", "name": f"Album {offset}"}
                return _new_releases_response([album], total=60, limit=20, offset=offset)
            if path == "/v1/artists":
                # Every album shares Radiohead's id, so one enrichment call suffices.
                return _artists_response(ARTIST_GENRES)
            raise AssertionError(path)

        async with SpotifyClient("id", "secret", transport=_transport(handle)) as c:
            records = await c.fetch_new_releases(pages=3, limit=20)

        assert offsets == [0, 20, 40]
        assert {r.title for r in records} == {"Album 0", "Album 20", "Album 40"}

    async def test_stops_when_the_catalog_is_exhausted(self):
        """total=20 with limit=20 means one page exists; asking for 5 must not
        request offsets past the end."""
        offsets = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.host == ACCOUNTS_HOST:
                return _token_response()
            if request.url.path == "/v1/browse/new-releases":
                offsets.append(int(request.url.params["offset"]))
                return _new_releases_response([KID_A], total=20, limit=20, offset=0)
            return _artists_response(ARTIST_GENRES)

        async with SpotifyClient("id", "secret", transport=_transport(handle)) as c:
            await c.fetch_new_releases(pages=5, limit=20)
        assert offsets == [0]

    async def test_retries_once_on_429_then_succeeds(self):
        calls = {"releases": 0}
        slept = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.host == ACCOUNTS_HOST:
                return _token_response()
            if request.url.path == "/v1/browse/new-releases":
                calls["releases"] += 1
                if calls["releases"] == 1:
                    return httpx.Response(429, headers={"Retry-After": "1"}, json={})
                return _new_releases_response([KID_A])
            return _artists_response(ARTIST_GENRES)

        async def fake_sleep(s):
            slept.append(s)

        async with SpotifyClient(
            "id", "secret", transport=_transport(handle), sleep=fake_sleep
        ) as c:
            records = await c.fetch_new_releases(pages=1)
        assert calls["releases"] == 2
        assert slept == [1.0]
        assert [r.title for r in records] == ["Kid A"]

    async def test_raises_on_a_bad_credential(self):
        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.host == ACCOUNTS_HOST:
                return httpx.Response(400, json={"error": "invalid_client"})
            raise AssertionError("should never reach the api with no token")

        async with SpotifyClient("bad", "bad", transport=_transport(handle)) as c:
            with pytest.raises(httpx.HTTPStatusError):
                await c.fetch_new_releases(pages=1)


class TestIngest:
    def _handler(self):
        second = {**KID_A, "id": "alt2", "name": "Amnesiac"}

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.host == ACCOUNTS_HOST:
                return _token_response()
            if request.url.path == "/v1/browse/new-releases":
                return _new_releases_response([KID_A, second])
            return _artists_response(ARTIST_GENRES)

        return handle

    async def test_writes_music_items_to_the_database(self, db_session):
        written = await ingest_spotify(
            db_session,
            client_id="id",
            client_secret="secret",
            pages=1,
            transport=_transport(self._handler()),
        )
        assert written == 2
        titles = (await db_session.scalars(select(Item.title).order_by(Item.title))).all()
        assert list(titles) == ["Amnesiac", "Kid A"]
        domains = (await db_session.scalars(select(Item.domain).distinct())).all()
        assert list(domains) == [Domain.MUSIC]

    async def test_a_second_ingest_does_not_duplicate(self, db_session):
        for _ in range(2):
            await ingest_spotify(
                db_session,
                client_id="id",
                client_secret="secret",
                pages=1,
                transport=_transport(self._handler()),
            )
        assert await db_session.scalar(select(func.count()).select_from(Item)) == 2
