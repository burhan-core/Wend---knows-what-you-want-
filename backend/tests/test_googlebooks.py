"""The Google Books source (slice 1C).

The books domain. Structurally the simplest client so far: one authenticated GET per
page, no token exchange (the key rides as a query parameter) and no enrichment call
(a volume carries its own description and categories). Like every source it produces
`CatalogRecord`s, so nothing below the boundary changes.

What makes books different from films and music is that the payload is *rich*:
volumes carry real descriptions, so embedding text is substantive without leaning on
genre lists. The awkward parts are shape, not policy:

  * every interesting field lives under `volumeInfo`, and most are optional;
  * `publishedDate` precision varies ("2003" vs "2023-03-02");
  * a volume with no description still has to embed sensibly;
  * `subject:` queries return the bare subject as the only category, so genre
    breadth has to come from the query set, not the response.

Exercised against `httpx.MockTransport`. No key, no network.
"""

import httpx
import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.googlebooks import (
    GoogleBooksClient,
    ingest_google_books,
    volume_to_record,
)
from app.models import Item
from app.models.enums import Domain

# A real-shaped volume from GET /books/v1/volumes?q=... - trimmed to the fields the
# normalizer reads, with values in the shapes the live API actually returns.
PERSUASION = {
    "id": "ZIGxEAAAQBAJ",
    "volumeInfo": {
        "title": "Persuasion",
        "authors": ["Jane Austen"],
        "publishedDate": "2023-03-02",
        "categories": ["Fiction", "Romance"],
        "description": (
            "The story concerns Anne Elliot, a young Englishwoman of 27 years, whose family "
            "is moving to lower their expenses and get out of debt, at the same time as the "
            "wars end and naval officers return home."
        ),
        "industryIdentifiers": [
            {"type": "ISBN_13", "identifier": "9783754991930"},
            {"type": "ISBN_10", "identifier": "3754991930"},
        ],
    },
}


class TestNormalization:
    """volume_to_record is pure: a volume dict in, a CatalogRecord out."""

    def test_external_id_namespaces_source_and_type(self):
        assert volume_to_record(PERSUASION).external_id == "googlebooks:volume:ZIGxEAAAQBAJ"

    def test_carries_the_title(self):
        assert volume_to_record(PERSUASION).title == "Persuasion"

    def test_appends_a_subtitle_to_the_title_when_present(self):
        """Non-fiction subtitles carry most of the meaning ("Sapiens" alone says
        little; "A Brief History of Humankind" says what it is)."""
        volume = {
            "id": "x",
            "volumeInfo": {
                **PERSUASION["volumeInfo"],
                "title": "Sapiens",
                "subtitle": "A Brief History of Humankind",
            },
        }
        assert volume_to_record(volume).title == "Sapiens: A Brief History of Humankind"

    def test_lists_the_authors(self):
        assert volume_to_record(PERSUASION).raw_metadata["authors"] == ["Jane Austen"]

    def test_extracts_a_year_from_a_full_date(self):
        assert volume_to_record(PERSUASION).raw_metadata["year"] == 2023

    def test_extracts_a_year_from_a_year_only_date(self):
        volume = {"id": "x", "volumeInfo": {**PERSUASION["volumeInfo"], "publishedDate": "2003"}}
        assert volume_to_record(volume).raw_metadata["year"] == 2003

    def test_a_missing_published_date_yields_no_year(self):
        volume = {
            "id": "x",
            "volumeInfo": {
                k: v for k, v in PERSUASION["volumeInfo"].items() if k != "publishedDate"
            },
        }
        assert volume_to_record(volume).raw_metadata.get("year") is None

    def test_carries_categories_as_genres(self):
        assert volume_to_record(PERSUASION).raw_metadata["genres"] == ["Fiction", "Romance"]

    def test_carries_the_description(self):
        assert "Anne Elliot" in volume_to_record(PERSUASION).raw_metadata["description"]

    def test_records_the_isbn13_when_present(self):
        """The stable, cross-catalog book identifier - worth keeping for later
        de-duplication against any other book source."""
        assert volume_to_record(PERSUASION).raw_metadata["isbn"] == "9783754991930"

    def test_falls_back_to_isbn10_when_there_is_no_isbn13(self):
        volume = {
            "id": "x",
            "volumeInfo": {
                **PERSUASION["volumeInfo"],
                "industryIdentifiers": [{"type": "ISBN_10", "identifier": "3754991930"}],
            },
        }
        assert volume_to_record(volume).raw_metadata["isbn"] == "3754991930"

    def test_ignores_non_isbn_identifiers(self):
        """Some volumes carry only a library id, which is not an ISBN."""
        volume = {
            "id": "x",
            "volumeInfo": {
                **PERSUASION["volumeInfo"],
                "industryIdentifiers": [{"type": "OTHER", "identifier": "STANFORD:36105128358061"}],
            },
        }
        assert volume_to_record(volume).raw_metadata.get("isbn") is None

    def test_a_volume_with_only_a_title_does_not_crash(self):
        """volumeInfo fields are almost all optional; a sparse volume must still
        normalize rather than raise mid-ingest."""
        record = volume_to_record({"id": "bare", "volumeInfo": {"title": "Untitled"}})
        assert record.title == "Untitled"
        assert record.raw_metadata["authors"] == []
        assert record.raw_metadata["genres"] == []
        assert record.raw_metadata["description"] == ""

    def test_produces_substantive_embedding_text(self):
        text = embedding_text(Domain.BOOK, volume_to_record(PERSUASION))
        assert "Jane Austen" in text
        assert "Anne Elliot" in text
        assert len(text) > 120


def _transport(handler):
    return httpx.MockTransport(handler)


async def _noop_sleep(_seconds):
    return None


def _volumes_response(volumes, *, total=None):
    total = total if total is not None else len(volumes)
    return httpx.Response(200, json={"totalItems": total, "items": volumes})


class TestClient:
    async def test_searches_and_normalizes(self):
        def handle(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/books/v1/volumes"
            return _volumes_response([PERSUASION])

        async with GoogleBooksClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_volumes("subject:fiction", pages=1)
        assert [r.title for r in records] == ["Persuasion"]

    async def test_sends_the_api_key(self):
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.params.get("key"))
            return _volumes_response([PERSUASION])

        async with GoogleBooksClient(
            "my-key", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            await c.search_volumes("subject:fiction", pages=1)
        assert seen == ["my-key"]

    async def test_walks_pages_by_start_index_and_stops_at_the_total(self):
        starts = []

        def handle(request: httpx.Request) -> httpx.Response:
            start = int(request.url.params.get("startIndex", 0))
            starts.append(start)
            volume = {
                "id": f"id-{start}",
                "volumeInfo": {**PERSUASION["volumeInfo"], "title": f"Book {start}"},
            }
            return _volumes_response([volume], total=40)

        async with GoogleBooksClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_volumes("subject:fiction", pages=4, limit=20)
        assert starts == [0, 20]  # totalItems=40, limit=20 -> two pages exist
        assert {r.title for r in records} == {"Book 0", "Book 20"}

    async def test_stops_when_a_page_comes_back_empty(self):
        """Google Books reports an approximate totalItems and can return a short or
        empty page before reaching it, so an empty page must end the walk."""
        starts = []

        def handle(request: httpx.Request) -> httpx.Response:
            start = int(request.url.params.get("startIndex", 0))
            starts.append(start)
            if start == 0:
                return _volumes_response([PERSUASION], total=1000)
            return httpx.Response(200, json={"totalItems": 1000})  # no "items" key at all

        async with GoogleBooksClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_volumes("subject:fiction", pages=5, limit=20)
        assert starts == [0, 20]
        assert len(records) == 1

    async def test_retries_once_on_429_then_succeeds(self):
        calls = {"n": 0}
        slept = []

        async def recording_sleep(seconds):
            slept.append(seconds)

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"}, json={})
            return _volumes_response([PERSUASION])

        async with GoogleBooksClient("k", transport=_transport(handle), sleep=recording_sleep) as c:
            records = await c.search_volumes("subject:fiction", pages=1)
        assert calls["n"] == 2
        assert slept == [2.0]
        assert [r.title for r in records] == ["Persuasion"]

    async def test_raises_on_a_bad_key(self):
        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "API key not valid"}})

        async with GoogleBooksClient("bad", transport=_transport(handle), sleep=_noop_sleep) as c:
            with pytest.raises(httpx.HTTPStatusError):
                await c.search_volumes("subject:fiction", pages=1)


class TestIngest:
    def _handler(self):
        second = {"id": "id-2", "volumeInfo": {**PERSUASION["volumeInfo"], "title": "Emma"}}

        def handle(request: httpx.Request) -> httpx.Response:
            return _volumes_response([PERSUASION, second])

        return handle

    async def test_writes_book_items_to_the_database(self, db_session):
        written = await ingest_google_books(
            db_session,
            api_key="k",
            queries=["subject:fiction"],
            pages=1,
            transport=_transport(self._handler()),
            sleep=_noop_sleep,
        )
        assert written == 2
        titles = (await db_session.scalars(select(Item.title).order_by(Item.title))).all()
        assert list(titles) == ["Emma", "Persuasion"]
        domains = (await db_session.scalars(select(Item.domain).distinct())).all()
        assert list(domains) == [Domain.BOOK]

    async def test_a_second_ingest_does_not_duplicate(self, db_session):
        for _ in range(2):
            await ingest_google_books(
                db_session,
                api_key="k",
                queries=["subject:fiction"],
                pages=1,
                transport=_transport(self._handler()),
                sleep=_noop_sleep,
            )
        assert await db_session.scalar(select(func.count()).select_from(Item)) == 2

    async def test_one_failing_query_does_not_discard_the_others(self, db_session):
        """Observed live: Google Books answered 503 "backendFailed" on one subject
        while others were fine, and the whole twelve-subject ingest died with it,
        throwing away every record already fetched. A catalog fill is a batch of
        independent searches, so one bad search costs its own results and no more."""

        def handle(request: httpx.Request) -> httpx.Response:
            if "poetry" in request.url.params.get("q", ""):
                return httpx.Response(503, json={"error": {"message": "backendFailed"}})
            return _volumes_response([PERSUASION])

        written = await ingest_google_books(
            db_session,
            api_key="k",
            queries=["subject:fiction", "subject:poetry", "subject:history"],
            pages=1,
            transport=_transport(handle),
            sleep=_noop_sleep,
        )
        # fiction and history each returned Persuasion; poetry failed and is skipped.
        assert written == 1
        titles = (await db_session.scalars(select(Item.title))).all()
        assert list(titles) == ["Persuasion"]

    async def test_every_query_failing_still_raises(self, db_session):
        """Tolerating partial failure must not quietly tolerate total failure - an
        ingest that fetched nothing at all is a broken run, not an empty catalog."""

        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": {"message": "backendFailed"}})

        with pytest.raises(httpx.HTTPStatusError):
            await ingest_google_books(
                db_session,
                api_key="k",
                queries=["subject:fiction", "subject:poetry"],
                pages=1,
                transport=_transport(handle),
                sleep=_noop_sleep,
            )
