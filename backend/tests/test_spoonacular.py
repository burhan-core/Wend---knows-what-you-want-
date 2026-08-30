"""The Spoonacular recipe source (slice 1C, the fifth and last domain).

Recipes are the one domain with no geography. A restaurant in Ponnani is useless
to someone in Kuwait, which is what drove ADR-0021's source choice; a biryani
recipe is the same recipe anywhere. So the coverage question here is cuisine
breadth, not location, and the ingest is organised by cuisine rather than place.

The interesting normalization decision is what is *not* described. Spoonacular's
`summary` is generated boilerplate - "costs 94 cents per serving", "this recipe
serves 6" - which says nothing about how a dish tastes and would dilute the
embedding. What does carry taste is the cuisine, the dish type, the diets and
above all the ingredient list: "curry powder, garam masala, ground coriander"
locates a dish far better than its price does.

Exercised against `httpx.MockTransport`; no key, no network, no quota burned.
"""

import httpx
import pytest
from sqlalchemy import func, select

from app.ingestion.catalog import embedding_text
from app.ingestion.spoonacular import (
    SpoonacularClient,
    ingest_spoonacular,
    recipe_to_record,
)
from app.models import Item
from app.models.enums import Domain

# A real-shaped result from complexSearch with addRecipeInformation=true and
# fillIngredients=true, trimmed to the fields the normalizer looks at.
CURRY = {
    "id": 798400,
    "title": "Spicy Black-Eyed Pea Curry with Swiss Chard",
    "readyInMinutes": 45,
    "servings": 6,
    "cuisines": ["Indian", "Asian"],
    "dishTypes": ["lunch", "main course"],
    "diets": ["gluten free", "vegan"],
    "summary": "This recipe <b>costs 94 cents per serving</b> and serves 6.",
    "extendedIngredients": [
        {"name": "black-eyed peas"},
        {"name": "curry powder"},
        {"name": "garam masala"},
        {"name": "swiss chard"},
    ],
}


class TestNormalization:
    """recipe_to_record is pure: a result dict in, a CatalogRecord out."""

    def test_external_id_namespaces_source_and_domain(self):
        assert recipe_to_record(CURRY).external_id == "spoonacular:recipe:798400"

    def test_carries_the_title(self):
        assert recipe_to_record(CURRY).title == "Spicy Black-Eyed Pea Curry with Swiss Chard"

    def test_describes_the_cuisine(self):
        assert recipe_to_record(CURRY).raw_metadata["cuisine"] == ["Indian", "Asian"]

    def test_describes_the_ingredients(self):
        # The strongest taste signal a recipe has: what is actually in it.
        assert recipe_to_record(CURRY).raw_metadata["ingredients"] == [
            "black-eyed peas",
            "curry powder",
            "garam masala",
            "swiss chard",
        ]

    def test_folds_dish_types_and_diets_into_tags(self):
        assert recipe_to_record(CURRY).raw_metadata["tags"] == [
            "lunch",
            "main course",
            "gluten free",
            "vegan",
        ]

    def test_does_not_describe_the_generated_summary(self):
        """Spoonacular's summary is templated boilerplate about price and
        servings. Storing it is fine; feeding it to the encoder is not, for the
        same reason ADR-0021 stores a restaurant's address without describing it -
        it identifies the thing rather than saying what it is like."""
        record = recipe_to_record(CURRY)
        assert "summary" not in record.raw_metadata
        assert "cents per serving" not in embedding_text(Domain.RECIPE, record)

    def test_keeps_timing_without_describing_it(self):
        """Useful to show on a card, meaningless as taste: 45 minutes describes
        effort, not flavour."""
        record = recipe_to_record(CURRY)
        assert record.raw_metadata["ready_in_minutes"] == 45
        assert "45" not in embedding_text(Domain.RECIPE, record)

    def test_survives_a_recipe_with_no_cuisine_tagged(self):
        bare = {"id": 1, "title": "Toast", "extendedIngredients": [{"name": "bread"}]}
        record = recipe_to_record(bare)
        assert record.raw_metadata["cuisine"] == []
        assert record.raw_metadata["ingredients"] == ["bread"]

    def test_strips_html_from_any_described_field(self):
        # Spoonacular embeds <b> tags; an encoder should never see markup.
        record = recipe_to_record(CURRY)
        assert "<b>" not in embedding_text(Domain.RECIPE, record)

    def test_produces_substantive_embedding_text(self):
        text = embedding_text(Domain.RECIPE, recipe_to_record(CURRY))
        assert "Indian" in text
        assert "garam masala" in text
        assert len(text) > 80


def _transport(handler):
    return httpx.MockTransport(handler)


async def _noop_sleep(_seconds):
    return None


def _search_response(results, *, total=None, offset=0):
    total = total if total is not None else len(results)
    return httpx.Response(
        200,
        json={"results": results, "offset": offset, "number": len(results), "totalResults": total},
    )


class TestClient:
    async def test_searches_and_normalizes(self):
        def handle(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/recipes/complexSearch"
            return _search_response([CURRY])

        async with SpoonacularClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_recipes("Indian", pages=1)
        assert [r.title for r in records] == ["Spicy Black-Eyed Pea Curry with Swiss Chard"]

    async def test_sends_the_api_key_and_asks_for_the_fields_it_needs(self):
        seen: list[httpx.URL] = []

        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.url)
            return _search_response([CURRY])

        async with SpoonacularClient(
            "secret-key", transport=_transport(handle), sleep=_noop_sleep
        ) as c:
            await c.search_recipes("Indian", pages=1)

        params = seen[0].params
        assert params["apiKey"] == "secret-key"
        # Without these two the response carries no cuisine and no ingredients,
        # which is everything the embedding would have been built from.
        assert params["addRecipeInformation"] == "true"
        assert params["fillIngredients"] == "true"
        assert params["cuisine"] == "Indian"

    async def test_walks_pages_by_offset_and_stops_at_the_total(self):
        offsets = []

        def handle(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params.get("offset", 0))
            offsets.append(offset)
            return _search_response(
                [{**CURRY, "id": 1000 + offset, "title": f"Recipe {offset}"}],
                total=40,
                offset=offset,
            )

        async with SpoonacularClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_recipes("Indian", pages=5, number=20)
        assert offsets == [0, 20]
        assert {r.title for r in records} == {"Recipe 0", "Recipe 20"}

    async def test_retries_a_transient_503_through_the_shared_policy(self):
        calls = {"n": 0}

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, json={})
            return _search_response([CURRY])

        async with SpoonacularClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            records = await c.search_recipes("Indian", pages=1)
        assert calls["n"] == 2
        assert len(records) == 1

    async def test_a_quota_402_fails_loudly_rather_than_retrying(self):
        """Spoonacular answers 402 when the daily point budget is spent. Retrying
        cannot succeed and only burns the next day's budget sooner."""
        calls = {"n": 0}

        def handle(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(402, json={"message": "Your daily points limit has been reached"})

        async with SpoonacularClient("k", transport=_transport(handle), sleep=_noop_sleep) as c:
            with pytest.raises(httpx.HTTPStatusError):
                await c.search_recipes("Indian", pages=1)
        assert calls["n"] == 1


class TestIngest:
    def _handler(self):
        second = {**CURRY, "id": 2, "title": "Tarte Tatin"}

        def handle(request: httpx.Request) -> httpx.Response:
            return _search_response([CURRY, second])

        return handle

    async def test_writes_recipe_items_to_the_database(self, db_session):
        written = await ingest_spoonacular(
            db_session,
            api_key="k",
            cuisines=["Indian"],
            pages=1,
            transport=_transport(self._handler()),
            sleep=_noop_sleep,
        )
        assert written == 2
        domains = (await db_session.scalars(select(Item.domain).distinct())).all()
        assert list(domains) == [Domain.RECIPE]

    async def test_a_second_ingest_does_not_duplicate(self, db_session):
        for _ in range(2):
            await ingest_spoonacular(
                db_session,
                api_key="k",
                cuisines=["Indian"],
                pages=1,
                transport=_transport(self._handler()),
                sleep=_noop_sleep,
            )
        assert await db_session.scalar(select(func.count()).select_from(Item)) == 2

    async def test_one_failing_cuisine_does_not_discard_the_others(self, db_session):
        """Same resilience the other multi-query ingests have: independent
        searches, so one failure costs its own results and no more."""

        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.params.get("cuisine") == "Thai":
                return httpx.Response(500, json={})
            return _search_response([CURRY])

        written = await ingest_spoonacular(
            db_session,
            api_key="k",
            cuisines=["Indian", "Thai", "Italian"],
            pages=1,
            transport=_transport(handle),
            sleep=_noop_sleep,
        )
        assert written == 1

    async def test_every_cuisine_failing_still_raises(self, db_session):
        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={})

        with pytest.raises(httpx.HTTPStatusError):
            await ingest_spoonacular(
                db_session,
                api_key="k",
                cuisines=["Indian", "Thai"],
                pages=1,
                transport=_transport(handle),
                sleep=_noop_sleep,
            )
