"""The TMDB films source (slice 1C).

Its only job is to turn TMDB's JSON into the same `CatalogRecord` every other
source produces, so nothing below the `CatalogRecord` boundary knows or cares
that films now come from an upstream API instead of the bundled seed (ADR-0013).

The client is exercised against `httpx.MockTransport`, never the network, so this
file runs from a clean checkout with no key and no internet - the same property
the seed catalog gives the rest of the pipeline.
"""

import httpx
import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.tmdb import TmdbClient, ingest_tmdb, movie_to_record
from app.models import Item
from app.models.enums import Domain

# A real-shaped slice of GET /movie/popular. Fields beyond these exist upstream;
# the normalizer must survive their presence and ignore the non-descriptive ones.
SOLARIS = {
    "id": 593,
    "title": "Solaris",
    "release_date": "1972-03-20",
    "genre_ids": [878, 18],
    "overview": (
        "A psychologist is sent to a space station orbiting a mysterious ocean "
        "planet, where the crew has been afflicted by strange phenomena tied to "
        "their own memories and guilt."
    ),
    "popularity": 17.42,
    "vote_average": 8.0,
    "original_language": "ru",
}

GENRE_MAP = {878: "Science Fiction", 18: "Drama", 28: "Action"}


class TestNormalization:
    """movie_to_record is pure: a TMDB dict plus a genre map, in; a CatalogRecord,
    out. Kept separate from the HTTP client so it is testable with no transport."""

    def test_external_id_namespaces_source_and_domain(self):
        """`tmdb:movie:{id}`, matching the seed's `seed:movie:{n}` convention, so
        ids never collide with another source's inside the movie domain."""
        record = movie_to_record(SOLARIS, GENRE_MAP)
        assert record.external_id == "tmdb:movie:593"

    def test_carries_the_title(self):
        assert movie_to_record(SOLARIS, GENRE_MAP).title == "Solaris"

    def test_extracts_the_release_year(self):
        assert movie_to_record(SOLARIS, GENRE_MAP).raw_metadata["year"] == 1972

    def test_maps_genre_ids_to_names(self):
        """The encoder reads genre *names*; ids are meaningless to a semantic space."""
        assert movie_to_record(SOLARIS, GENRE_MAP).raw_metadata["genres"] == [
            "Science Fiction",
            "Drama",
        ]

    def test_keeps_the_overview(self):
        assert "psychologist" in movie_to_record(SOLARIS, GENRE_MAP).raw_metadata["overview"]

    def test_a_missing_release_date_yields_no_year(self):
        """Upcoming or undated films have release_date "" - it must not crash or
        fabricate a year."""
        record = movie_to_record({**SOLARIS, "release_date": ""}, GENRE_MAP)
        assert record.raw_metadata.get("year") is None

    def test_an_unknown_genre_id_is_dropped_not_guessed(self):
        record = movie_to_record({**SOLARIS, "genre_ids": [878, 99999]}, GENRE_MAP)
        assert record.raw_metadata["genres"] == ["Science Fiction"]

    def test_produces_substantive_embedding_text(self):
        """The seed catalog asserts every record embeds from >80 chars; an upstream
        record must clear the same bar or it pollutes the shared space."""
        text = embedding_text(Domain.MOVIE, movie_to_record(SOLARIS, GENRE_MAP))
        assert len(text) > 80
        assert "Science Fiction" in text


def _transport(handler):
    return httpx.MockTransport(handler)


def _genre_response():
    return httpx.Response(
        200,
        json={"genres": [{"id": k, "name": v} for k, v in GENRE_MAP.items()]},
    )


class TestClient:
    async def test_fetches_and_normalizes_a_page(self):
        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/3/genre/movie/list":
                return _genre_response()
            if request.url.path == "/3/movie/popular":
                return httpx.Response(200, json={"page": 1, "results": [SOLARIS], "total_pages": 1})
            raise AssertionError(f"unexpected path {request.url.path}")

        async with TmdbClient(token="t", transport=_transport(handle)) as client:
            records = await client.fetch_popular_movies(pages=1)

        assert [r.title for r in records] == ["Solaris"]
        assert records[0].raw_metadata["genres"] == ["Science Fiction", "Drama"]

    async def test_authenticates_with_a_bearer_token(self):
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers.get("authorization"))
            if request.url.path == "/3/genre/movie/list":
                return _genre_response()
            return httpx.Response(200, json={"page": 1, "results": [SOLARIS], "total_pages": 1})

        async with TmdbClient(token="secret-token", transport=_transport(handle)) as client:
            await client.fetch_popular_movies(pages=1)

        assert seen and all(h == "Bearer secret-token" for h in seen)

    async def test_walks_multiple_pages(self):
        pages_requested = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/3/genre/movie/list":
                return _genre_response()
            page = int(request.url.params["page"])
            pages_requested.append(page)
            movie = {**SOLARIS, "id": 500 + page, "title": f"Film {page}"}
            return httpx.Response(200, json={"page": page, "results": [movie], "total_pages": 3})

        async with TmdbClient(token="t", transport=_transport(handle)) as client:
            records = await client.fetch_popular_movies(pages=3)

        assert pages_requested == [1, 2, 3]
        assert {r.title for r in records} == {"Film 1", "Film 2", "Film 3"}

    async def test_stops_at_the_last_page_even_if_more_were_asked_for(self):
        """total_pages=1 upstream means page 2 does not exist; requesting 5 must
        not spin off four requests for pages TMDB will 4xx on."""
        requested = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/3/genre/movie/list":
                return _genre_response()
            requested.append(int(request.url.params["page"]))
            return httpx.Response(200, json={"page": 1, "results": [SOLARIS], "total_pages": 1})

        async with TmdbClient(token="t", transport=_transport(handle)) as client:
            await client.fetch_popular_movies(pages=5)

        assert requested == [1]

    async def test_retries_once_on_429_then_succeeds(self):
        """TMDB throttles with 429 + Retry-After. A transient throttle must not
        abort an ingest; sleep is injected so the test does not actually wait."""
        calls = {"popular": 0}
        slept = []

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/3/genre/movie/list":
                return _genre_response()
            calls["popular"] += 1
            if calls["popular"] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"}, json={})
            return httpx.Response(200, json={"page": 1, "results": [SOLARIS], "total_pages": 1})

        async def fake_sleep(seconds):
            slept.append(seconds)

        async with TmdbClient(token="t", transport=_transport(handle), sleep=fake_sleep) as client:
            records = await client.fetch_popular_movies(pages=1)

        assert calls["popular"] == 2
        assert slept == [2.0]
        assert [r.title for r in records] == ["Solaris"]

    async def test_raises_on_a_non_transient_error(self):
        """A 401 (bad key) is not something to retry into oblivion - fail loudly."""

        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"status_message": "invalid token"})

        async with TmdbClient(token="bad", transport=_transport(handle)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await client.fetch_popular_movies(pages=1)


class TestIngest:
    """The runner that lands TMDB films in the database, the mirror of
    ingest_seed_catalog. It goes through upsert_items, so it inherits idempotency
    and the (domain, external_id) key for free."""

    def _handler(self):
        second = {**SOLARIS, "id": 264, "title": "Stalker"}

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/3/genre/movie/list":
                return _genre_response()
            return httpx.Response(
                200, json={"page": 1, "results": [SOLARIS, second], "total_pages": 1}
            )

        return handle

    async def test_writes_the_fetched_films_to_the_database(self, db_session):
        written = await ingest_tmdb(
            db_session, token="t", pages=1, transport=_transport(self._handler())
        )
        assert written == 2
        titles = (await db_session.scalars(select(Item.title).order_by(Item.title))).all()
        assert list(titles) == ["Solaris", "Stalker"]
        domains = (await db_session.scalars(select(Item.domain).distinct())).all()
        assert list(domains) == [Domain.MOVIE]

    async def test_a_second_ingest_does_not_duplicate(self, db_session):
        """A nightly refresh re-sees the same popular list; it must upsert, not grow."""
        await ingest_tmdb(db_session, token="t", pages=1, transport=_transport(self._handler()))
        await ingest_tmdb(db_session, token="t", pages=1, transport=_transport(self._handler()))
        assert await db_session.scalar(select(func.count()).select_from(Item)) == 2
