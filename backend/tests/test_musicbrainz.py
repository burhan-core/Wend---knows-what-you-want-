"""The MusicBrainz music source (slice 1C).

Chosen over Spotify for the music domain because Spotify's Web API now requires the
app owner to hold a Premium subscription (ADR-0019); MusicBrainz is free, open and
needs no auth at all. Like every source it produces `CatalogRecord`s, so the
pipeline below the boundary is untouched.

Two things distinguish it, and both are load-bearing:

  * It **requires a descriptive User-Agent** identifying the application, and blocks
    requests without one. The client sets it on every request.
  * It permits **one request per second** for anonymous callers and answers 503
    when that is exceeded, so the client paces itself and backs off once on 503.

Exercised against `httpx.MockTransport`; the injected sleep means the rate limit
costs the test suite nothing.
"""

import httpx
import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.musicbrainz import (
    MusicBrainzClient,
    ingest_musicbrainz,
    release_group_to_record,
)
from app.models import Item
from app.models.enums import Domain

# A real-shaped release-group from GET /ws/2/release-group?query=...&fmt=json.
# Tags arrive on the search result itself - no separate enrichment call, unlike
# Spotify - and carry counts, which the normalizer uses to order them by salience.
KIND_OF_BLUE = {
    "id": "1c2c9d40-3b3b-4b7b-9a5e-000000000001",
    "title": "Kind of Blue",
    "first-release-date": "1959-08-17",
    "primary-type": "Album",
    "artist-credit": [{"name": "Miles Davis", "artist": {"id": "aaaa", "name": "Miles Davis"}}],
    # A realistic tag spread: MusicBrainz release-groups carry many folksonomy tags,
    # not two or three. The two count=2 tags exercise the name tiebreak.
    "tags": [
        {"count": 9, "name": "jazz"},
        {"count": 5, "name": "modal jazz"},
        {"count": 2, "name": "cool jazz"},
        {"count": 2, "name": "bebop"},
        {"count": 1, "name": "hard bop"},
    ],
}


class TestNormalization:
    """release_group_to_record is pure: a release-group dict in, a CatalogRecord
    out. No I/O, no transport."""

    def test_external_id_namespaces_source_and_type(self):
        assert (
            release_group_to_record(KIND_OF_BLUE).external_id
            == "musicbrainz:release-group:1c2c9d40-3b3b-4b7b-9a5e-000000000001"
        )

    def test_carries_the_album_title(self):
        assert release_group_to_record(KIND_OF_BLUE).title == "Kind of Blue"

    def test_lists_the_artists_by_name(self):
        assert release_group_to_record(KIND_OF_BLUE).raw_metadata["artists"] == ["Miles Davis"]

    def test_handles_a_multi_artist_credit(self):
        """artist-credit is a list; a collaboration has more than one entry."""
        rg = {
            **KIND_OF_BLUE,
            "artist-credit": [
                {"name": "Herbie Hancock", "artist": {}},
                {"name": "Wayne Shorter", "artist": {}},
            ],
        }
        assert release_group_to_record(rg).raw_metadata["artists"] == [
            "Herbie Hancock",
            "Wayne Shorter",
        ]

    def test_extracts_a_year_from_a_full_date(self):
        assert release_group_to_record(KIND_OF_BLUE).raw_metadata["year"] == 1959

    def test_extracts_a_year_from_a_year_only_date(self):
        """MusicBrainz date precision varies; some release-groups date to "1968"."""
        assert (
            release_group_to_record({**KIND_OF_BLUE, "first-release-date": "1968"}).raw_metadata[
                "year"
            ]
            == 1968
        )

    def test_a_missing_release_date_yields_no_year(self):
        assert (
            release_group_to_record({**KIND_OF_BLUE, "first-release-date": ""}).raw_metadata.get(
                "year"
            )
            is None
        )

    def test_orders_genres_by_tag_count_then_name(self):
        """Most-agreed tags first, then alphabetical on ties, deterministically, so
        the same record always produces the same embedding text and a refresh does
        not re-embed it. Here bebop and cool jazz both have count 2 -> alphabetical."""
        assert release_group_to_record(KIND_OF_BLUE).raw_metadata["genres"] == [
            "jazz",
            "modal jazz",
            "bebop",
            "cool jazz",
            "hard bop",
        ]

    def test_a_release_group_with_no_tags_does_not_crash(self):
        rg = {k: v for k, v in KIND_OF_BLUE.items() if k != "tags"}
        assert release_group_to_record(rg).raw_metadata["genres"] == []

    def test_produces_substantive_embedding_text(self):
        text = embedding_text(Domain.MUSIC, release_group_to_record(KIND_OF_BLUE))
        assert len(text) > 80
        assert "jazz" in text
        assert "Miles Davis" in text


def _transport(handler):
    return httpx.MockTransport(handler)


async def _noop_sleep(_seconds):
    return None


def _search_response(groups, *, count=None, offset=0):
    count = count if count is not None else len(groups)
    return httpx.Response(
        200, json={"created": "x", "count": count, "offset": offset, "release-groups": groups}
    )


class TestClient:
    async def test_searches_and_normalizes(self):
        def handle(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/ws/2/release-group"
            return _search_response([KIND_OF_BLUE])

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            records = await c.search_release_groups("tag:jazz", pages=1)
        assert [r.title for r in records] == ["Kind of Blue"]
        assert records[0].raw_metadata["genres"][0] == "jazz"

    async def test_identifies_itself_with_the_user_agent(self):
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers.get("user-agent"))
            return _search_response([KIND_OF_BLUE])

        ua = "Wend/0.1.0 ( contact@example.com )"
        async with MusicBrainzClient(ua, transport=_transport(handle), sleep=_noop_sleep) as c:
            await c.search_release_groups("tag:jazz", pages=1)
        assert seen and all(agent == ua for agent in seen)

    async def test_requests_json(self):
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.params.get("fmt"))
            return _search_response([KIND_OF_BLUE])

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            await c.search_release_groups("tag:jazz", pages=1)
        assert seen == ["json"]

    async def test_walks_pages_by_offset_and_stops_at_the_count(self):
        offsets = []

        def handle(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params.get("offset", 0))
            offsets.append(offset)
            group = {**KIND_OF_BLUE, "id": f"id-{offset}", "title": f"Album {offset}"}
            return _search_response([group], count=50, offset=offset)

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            records = await c.search_release_groups("tag:jazz", pages=3, limit=25)
        assert offsets == [0, 25]  # count=50, limit=25 -> only two pages exist
        assert {r.title for r in records} == {"Album 0", "Album 25"}

    async def test_paces_itself_between_requests(self):
        """One request per second: the client must sleep between calls, but not
        before the first (that would just add latency for no reason)."""
        slept = []

        async def recording_sleep(seconds):
            slept.append(seconds)

        def handle(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params.get("offset", 0))
            return _search_response(
                [{**KIND_OF_BLUE, "id": f"id-{offset}"}], count=50, offset=offset
            )

        async with MusicBrainzClient(
            "Wend/test (x@y.z)",
            transport=_transport(handle),
            sleep=recording_sleep,
            rate_limit_seconds=1.0,
        ) as c:
            await c.search_release_groups("tag:jazz", pages=2, limit=25)
        assert slept == [1.0]  # one gap between two requests, none before the first

    async def test_retries_repeatedly_on_503_with_growing_backoff(self):
        """One retry is not enough, and this is not hypothetical: a single
        transient 503 on the very first request killed a real ingest run that
        MusicBrainz then served fine seconds later. The service asks callers to
        back off rather than give up, so the client retries several times with
        exponentially growing gaps."""
        calls = {"n": 0}
        slept = []

        async def recording_sleep(seconds):
            slept.append(seconds)

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] <= 3:
                return httpx.Response(503, json={})
            return _search_response([KIND_OF_BLUE])

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=recording_sleep
        ) as c:
            records = await c.search_release_groups("tag:jazz", pages=1)

        assert calls["n"] == 4
        # Doubling, not a flat wait: a service shedding load recovers faster if
        # callers spread out rather than all returning at the same interval.
        assert slept == [1.0, 2.0, 4.0]
        assert [r.title for r in records] == ["Kind of Blue"]

    async def test_retry_after_wins_when_it_asks_for_longer(self):
        """A server naming its own delay knows better than our backoff curve;
        we take whichever is longer rather than hammering it sooner."""
        slept = []

        async def recording_sleep(seconds):
            slept.append(seconds)

        calls = {"n": 0}

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, headers={"Retry-After": "9"}, json={})
            return _search_response([KIND_OF_BLUE])

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=recording_sleep
        ) as c:
            await c.search_release_groups("tag:jazz", pages=1)
        assert slept == [9.0]

    async def test_gives_up_after_the_retry_budget(self):
        """Retrying forever would hang an ingest on a genuinely down service."""
        calls = {"n": 0}

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(503, json={})

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            with pytest.raises(httpx.HTTPStatusError):
                await c.search_release_groups("tag:jazz", pages=1)
        assert calls["n"] == 5  # the initial attempt plus four retries

    async def test_raises_on_a_persistent_error(self):
        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": "bad query"})

        async with MusicBrainzClient(
            "Wend/test (x@y.z)", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            with pytest.raises(httpx.HTTPStatusError):
                await c.search_release_groups("tag:jazz", pages=1)


class TestIngest:
    def _handler(self):
        second = {**KIND_OF_BLUE, "id": "id-2", "title": "A Love Supreme"}

        def handle(request: httpx.Request) -> httpx.Response:
            return _search_response([KIND_OF_BLUE, second])

        return handle

    async def test_writes_music_items_to_the_database(self, db_session):
        written = await ingest_musicbrainz(
            db_session,
            user_agent="Wend/test (x@y.z)",
            queries=["tag:jazz"],
            pages=1,
            transport=_transport(self._handler()),
            sleep=_noop_sleep,
        )
        assert written == 2
        titles = (await db_session.scalars(select(Item.title).order_by(Item.title))).all()
        assert list(titles) == ["A Love Supreme", "Kind of Blue"]
        domains = (await db_session.scalars(select(Item.domain).distinct())).all()
        assert list(domains) == [Domain.MUSIC]

    async def test_a_second_ingest_does_not_duplicate(self, db_session):
        for _ in range(2):
            await ingest_musicbrainz(
                db_session,
                user_agent="Wend/test (x@y.z)",
                queries=["tag:jazz"],
                pages=1,
                transport=_transport(self._handler()),
                sleep=_noop_sleep,
            )
        assert await db_session.scalar(select(func.count()).select_from(Item)) == 2

    async def test_one_failing_query_does_not_discard_the_others(self, db_session):
        """The eight genre searches are independent; one shedding a 503 after its
        retry budget should not throw away the seven that worked."""

        def handle(request: httpx.Request) -> httpx.Response:
            if "rock" in request.url.params.get("query", ""):
                return httpx.Response(503, json={})
            return _search_response([KIND_OF_BLUE])

        written = await ingest_musicbrainz(
            db_session,
            user_agent="Wend/test (x@y.z)",
            queries=["tag:jazz", "tag:rock", "tag:folk"],
            pages=1,
            transport=_transport(handle),
            sleep=_noop_sleep,
        )
        assert written == 1
        titles = (await db_session.scalars(select(Item.title))).all()
        assert list(titles) == ["Kind of Blue"]

    async def test_every_query_failing_still_raises(self, db_session):
        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={})

        with pytest.raises(httpx.HTTPStatusError):
            await ingest_musicbrainz(
                db_session,
                user_agent="Wend/test (x@y.z)",
                queries=["tag:jazz", "tag:rock"],
                pages=1,
                transport=_transport(handle),
                sleep=_noop_sleep,
            )
