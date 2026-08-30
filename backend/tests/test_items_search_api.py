"""GET /api/v1/items/search - local catalog only in slice 1B.

The upstream-API fallback (and therefore the 503 in docs/API_SPEC.md) arrives with
the catalog clients in slice 1C. Until then a miss is an empty list, not an error:
an empty catalog is the expected state, not a failure.
"""

import pytest

from app.models import Item
from app.models.enums import Domain


@pytest.fixture
async def catalog(db_session):
    items = [
        Item(domain=Domain.MOVIE, title="Blade Runner", external_id="tmdb:78"),
        Item(domain=Domain.MOVIE, title="Blade Runner 2049", external_id="tmdb:335984"),
        Item(domain=Domain.MOVIE, title="Arrival", external_id="tmdb:329865"),
        Item(domain=Domain.BOOK, title="Blade Runner: The Novel", external_id="gb:abc"),
        Item(domain=Domain.MUSIC, title="Blade", external_id="sp:xyz"),
    ]
    db_session.add_all(items)
    await db_session.flush()
    return items


async def test_search_returns_matching_items_in_the_domain(client, catalog):
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "blade"})
    assert response.status_code == 200
    titles = [item["title"] for item in response.json()["items"]]
    assert set(titles) == {"Blade Runner", "Blade Runner 2049"}


async def test_search_is_case_insensitive(client, catalog):
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "BLADE"})
    assert len(response.json()["items"]) == 2


async def test_search_matches_a_substring_not_only_a_prefix(client, catalog):
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "runner"})
    assert len(response.json()["items"]) == 2


async def test_search_does_not_leak_across_domains(client, catalog):
    """`domain` is load-bearing (docs/DATA_MODEL.md), so it filters, not ranks."""
    response = await client.get("/api/v1/items/search", params={"domain": "book", "q": "blade"})
    titles = [item["title"] for item in response.json()["items"]]
    assert titles == ["Blade Runner: The Novel"]


async def test_each_result_carries_the_shape_the_client_renders(client, catalog):
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "arrival"})
    (item,) = response.json()["items"]
    assert set(item) == {"item_id", "domain", "title", "subtitle", "image_url"}
    assert item["domain"] == "movie"
    assert item["title"] == "Arrival"


async def test_subtitle_and_image_url_come_from_raw_metadata(client, db_session):
    db_session.add(
        Item(
            domain=Domain.MOVIE,
            title="Stalker",
            external_id="tmdb:1398",
            raw_metadata={"year": "1979", "image_url": "https://example.test/stalker.jpg"},
        )
    )
    await db_session.flush()

    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "stalker"})
    (item,) = response.json()["items"]
    assert item["subtitle"] == "1979"
    assert item["image_url"] == "https://example.test/stalker.jpg"


async def test_missing_metadata_yields_nulls_not_an_error(client, catalog):
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "arrival"})
    (item,) = response.json()["items"]
    assert item["subtitle"] is None
    assert item["image_url"] is None


async def test_no_local_match_is_an_empty_list_not_a_503(client, catalog):
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "zzzz"})
    assert response.status_code == 200
    assert response.json()["items"] == []


async def test_limit_defaults_to_ten(client, db_session):
    db_session.add_all(
        Item(domain=Domain.MUSIC, title=f"Track {n}", external_id=f"sp:{n}") for n in range(15)
    )
    await db_session.flush()

    response = await client.get("/api/v1/items/search", params={"domain": "music", "q": "track"})
    assert len(response.json()["items"]) == 10


async def test_limit_is_honoured(client, catalog):
    response = await client.get(
        "/api/v1/items/search", params={"domain": "movie", "q": "blade", "limit": 1}
    )
    assert len(response.json()["items"]) == 1


async def test_an_unknown_domain_is_422(client):
    response = await client.get("/api/v1/items/search", params={"domain": "podcast", "q": "x"})
    assert response.status_code == 422


async def test_q_is_required(client):
    response = await client.get("/api/v1/items/search", params={"domain": "movie"})
    assert response.status_code == 422


async def test_a_wildcard_in_q_is_matched_literally(client, catalog):
    """`%` must not act as a LIKE wildcard that returns the whole catalog."""
    response = await client.get("/api/v1/items/search", params={"domain": "movie", "q": "%"})
    assert response.json()["items"] == []
