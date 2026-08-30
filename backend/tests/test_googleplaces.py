"""The Google Places source (slice 1C, restaurants).

The restaurants domain, and the only source that meets the actual requirement:
coverage in small Indian towns and in Kuwait, *with* review text. OpenStreetMap was
measured first and covers those places by name but carries almost no content (12
restaurants in Ponnani, Kerala; zero with a cuisine tag), and Yelp barely exists
outside North America and Western Europe. See ADR-0021.

Three things make this client unlike the others:

  * **POST, not GET**, to `places:searchText`, with a mandatory `X-Goog-FieldMask`
    header naming every field wanted. Omitting it is an error, and it determines
    both the response shape and the billing tier.
  * **Token pagination.** Places hands back an opaque `nextPageToken` rather than an
    offset, so the page loop threads a token instead of arithmetic.
  * **Reviews are the payload.** A restaurant has no synopsis; what visitors wrote is
    the only real taste signal, so review text goes into the embedding - capped, so
    it cannot swamp the encoder.

Exercised against `httpx.MockTransport`. No key, no network.
"""

import httpx
import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.googleplaces import (
    MAX_REVIEWS,
    REVIEW_CHAR_CAP,
    GooglePlacesClient,
    ingest_google_places,
    place_to_record,
)
from app.models import Item
from app.models.enums import Domain

# A real-shaped place from POST /v1/places:searchText. `types` mixes one genuine
# cuisine signal with Google's structural filler, which the normalizer strips.
BOMBAY_HOTEL = {
    "id": "ChIJxxxxxxxxxxxxxxxxxxxxxx",
    "displayName": {"text": "Bombay Hotel", "languageCode": "en"},
    "formattedAddress": "TB Rd, Ponnani, Kerala 679577, India",
    "types": ["indian_restaurant", "restaurant", "food", "point_of_interest", "establishment"],
    "primaryType": "indian_restaurant",
    "rating": 4.3,
    "userRatingCount": 214,
    "priceLevel": "PRICE_LEVEL_INEXPENSIVE",
    "editorialSummary": {"text": "Unfussy local spot for Malabar biryani and seafood."},
    "reviews": [
        {
            "rating": 5,
            "text": {"text": "The fish biryani is unbelievable, and the place is packed at lunch."},
        },
        {"rating": 4, "text": {"text": "Simple, cheap, very good. Try the mutton."}},
    ],
}


class TestNormalization:
    """place_to_record is pure: a place dict in, a CatalogRecord out."""

    def test_external_id_namespaces_source_and_type(self):
        assert (
            place_to_record(BOMBAY_HOTEL).external_id
            == "googleplaces:place:ChIJxxxxxxxxxxxxxxxxxxxxxx"
        )

    def test_carries_the_display_name(self):
        assert place_to_record(BOMBAY_HOTEL).title == "Bombay Hotel"

    def test_keeps_the_cuisine_and_strips_googles_structural_types(self):
        """`point_of_interest` and `establishment` describe every business on earth;
        they would make unrelated places look alike in a semantic space."""
        assert place_to_record(BOMBAY_HOTEL).raw_metadata["cuisine"] == ["indian"]

    def test_keeps_a_meaningful_venue_type_that_is_not_a_cuisine(self):
        place = {**BOMBAY_HOTEL, "types": ["cafe", "bakery", "food", "establishment"]}
        assert place_to_record(place).raw_metadata["cuisine"] == ["cafe", "bakery"]

    def test_a_place_with_only_structural_types_yields_no_cuisine(self):
        place = {**BOMBAY_HOTEL, "types": ["restaurant", "food", "point_of_interest"]}
        assert place_to_record(place).raw_metadata["cuisine"] == []

    def test_carries_the_editorial_summary_as_the_description(self):
        assert "Malabar biryani" in place_to_record(BOMBAY_HOTEL).raw_metadata["description"]

    def test_carries_review_text(self):
        """The whole point of choosing Places over OSM."""
        reviews = place_to_record(BOMBAY_HOTEL).raw_metadata["reviews"]
        assert len(reviews) == 2
        assert "fish biryani" in reviews[0]

    def test_caps_the_number_of_reviews(self):
        many = {**BOMBAY_HOTEL, "reviews": [{"text": {"text": f"review {i}"}} for i in range(12)]}
        assert len(place_to_record(many).raw_metadata["reviews"]) == MAX_REVIEWS

    def test_truncates_an_overlong_review(self):
        """An unbounded review would crowd every other key out of the encoder's window."""
        long_review = {**BOMBAY_HOTEL, "reviews": [{"text": {"text": "x" * 2000}}]}
        assert len(place_to_record(long_review).raw_metadata["reviews"][0]) <= REVIEW_CHAR_CAP

    def test_skips_a_rating_only_review_with_no_text(self):
        """Plenty of Google reviews are a star rating and nothing else."""
        place = {
            **BOMBAY_HOTEL,
            "reviews": [{"rating": 5}, {"rating": 4, "text": {"text": "Good"}}],
        }
        assert place_to_record(place).raw_metadata["reviews"] == ["Good"]

    def test_falls_back_to_original_text_for_a_translated_review(self):
        """Non-English reviews arrive with the translation in `text` and the original
        in `originalText`; when Google supplies only the latter, use it."""
        place = {**BOMBAY_HOTEL, "reviews": [{"originalText": {"text": "مطعم ممتاز"}}]}
        assert place_to_record(place).raw_metadata["reviews"] == ["مطعم ممتاز"]

    def test_records_the_locality_but_keeps_it_out_of_the_embedding(self):
        """An address is an identifier, not a taste. It is stored, not described."""
        record = place_to_record(BOMBAY_HOTEL)
        assert "Ponnani" in record.raw_metadata["address"]
        assert "Ponnani" not in embedding_text(Domain.RESTAURANT, record)

    def test_records_rating_and_price_without_embedding_them(self):
        record = place_to_record(BOMBAY_HOTEL)
        assert record.raw_metadata["rating"] == 4.3
        assert record.raw_metadata["rating_count"] == 214
        assert record.raw_metadata["price_level"] == "inexpensive"
        text = embedding_text(Domain.RESTAURANT, record)
        assert "4.3" not in text

    def test_a_sparse_place_does_not_crash(self):
        """Most fields are optional; a bare place must still normalize."""
        record = place_to_record({"id": "bare", "displayName": {"text": "Nameless Cafe"}})
        assert record.title == "Nameless Cafe"
        assert record.raw_metadata["reviews"] == []
        assert record.raw_metadata["cuisine"] == []

    def test_produces_substantive_embedding_text_from_reviews(self):
        text = embedding_text(Domain.RESTAURANT, place_to_record(BOMBAY_HOTEL))
        assert "biryani" in text
        assert "indian" in text
        assert len(text) > 120


def _transport(handler):
    return httpx.MockTransport(handler)


async def _noop_sleep(_seconds):
    return None


def _search_response(places, *, next_token=None):
    body = {"places": places}
    if next_token:
        body["nextPageToken"] = next_token
    return httpx.Response(200, json=body)


class TestClient:
    async def test_searches_and_normalizes(self):
        def handle(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/v1/places:searchText"
            return _search_response([BOMBAY_HOTEL])

        async with GooglePlacesClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_places("restaurants in Ponnani", pages=1)
        assert [r.title for r in records] == ["Bombay Hotel"]

    async def test_sends_the_api_key_header(self):
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers.get("x-goog-api-key"))
            return _search_response([BOMBAY_HOTEL])

        async with GooglePlacesClient(
            "my-key", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            await c.search_places("restaurants in Ponnani", pages=1)
        assert seen == ["my-key"]

    async def test_sends_a_field_mask_requesting_reviews(self):
        """The field mask is mandatory, and it is what makes reviews arrive at all."""
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers.get("x-goog-fieldmask"))
            return _search_response([BOMBAY_HOTEL])

        async with GooglePlacesClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            await c.search_places("restaurants in Ponnani", pages=1)
        assert seen and "places.reviews" in seen[0]
        assert "places.id" in seen[0]

    async def test_sends_the_query_in_the_body(self):
        seen = []

        def handle(request: httpx.Request) -> httpx.Response:
            import json

            seen.append(json.loads(request.content))
            return _search_response([BOMBAY_HOTEL])

        async with GooglePlacesClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            await c.search_places("restaurants in Jahra Kuwait", pages=1)
        assert seen[0]["textQuery"] == "restaurants in Jahra Kuwait"

    async def test_follows_the_next_page_token(self):
        import json

        tokens = []

        def handle(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            tokens.append(body.get("pageToken"))
            page = len(tokens)
            place = {**BOMBAY_HOTEL, "id": f"id-{page}", "displayName": {"text": f"Place {page}"}}
            # Third page returns no token, ending the walk.
            return _search_response([place], next_token=f"tok{page}" if page < 3 else None)

        async with GooglePlacesClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_places("restaurants in Ponnani", pages=5)
        assert tokens == [None, "tok1", "tok2"]
        assert {r.title for r in records} == {"Place 1", "Place 2", "Place 3"}

    async def test_stops_at_the_requested_page_count(self):
        calls = {"n": 0}

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _search_response([{**BOMBAY_HOTEL, "id": f"id-{calls['n']}"}], next_token="more")

        async with GooglePlacesClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            await c.search_places("restaurants in Ponnani", pages=2)
        assert calls["n"] == 2

    async def test_retries_once_on_429(self):
        calls = {"n": 0}
        slept = []

        async def recording_sleep(seconds):
            slept.append(seconds)

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"}, json={})
            return _search_response([BOMBAY_HOTEL])

        async with GooglePlacesClient(
            "k", transport=_transport(handle), sleep=recording_sleep
        ) as c:
            records = await c.search_places("restaurants in Ponnani", pages=1)
        assert calls["n"] == 2
        assert slept == [2.0]
        assert len(records) == 1

    async def test_raises_on_a_blocked_key(self):
        """A key not enabled for Places answers 403 API_KEY_SERVICE_BLOCKED; that must
        fail loudly rather than silently ingesting nothing."""

        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"error": {"status": "PERMISSION_DENIED"}})

        async with GooglePlacesClient(
            "blocked", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            with pytest.raises(httpx.HTTPStatusError):
                await c.search_places("restaurants in Ponnani", pages=1)


class TestIngest:
    def _handler(self):
        second = {**BOMBAY_HOTEL, "id": "id-2", "displayName": {"text": "Ikkayees Biriyani"}}

        def handle(request: httpx.Request) -> httpx.Response:
            return _search_response([BOMBAY_HOTEL, second])

        return handle

    async def test_writes_restaurant_items_to_the_database(self, db_session):
        written = await ingest_google_places(
            db_session,
            api_key="k",
            locations=["Ponnani, Kerala"],
            pages=1,
            transport=_transport(self._handler()),
            sleep=_noop_sleep,
        )
        assert written == 2
        titles = (await db_session.scalars(select(Item.title).order_by(Item.title))).all()
        assert list(titles) == ["Bombay Hotel", "Ikkayees Biriyani"]
        domains = (await db_session.scalars(select(Item.domain).distinct())).all()
        assert list(domains) == [Domain.RESTAURANT]

    async def test_a_second_ingest_does_not_duplicate(self, db_session):
        """Also the ToS-mandated refresh path: re-running updates in place rather
        than accumulating copies (ADR-0021)."""
        for _ in range(2):
            await ingest_google_places(
                db_session,
                api_key="k",
                locations=["Ponnani, Kerala"],
                pages=1,
                transport=_transport(self._handler()),
                sleep=_noop_sleep,
            )
        assert await db_session.scalar(select(func.count()).select_from(Item)) == 2
