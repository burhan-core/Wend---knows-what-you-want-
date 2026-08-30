"""Ingest recipes from Spoonacular into the catalog (slice 1C, recipes).

Run from backend/ with the datastores up and SPOONACULAR_API_KEY set in .env:

    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_spoonacular.py --pages 1

Spoonacular's free tier is billed in points per day, and complexSearch with
`addRecipeInformation` costs more than a bare search. The default is one page per
cuisine for that reason - a deliberately small run rather than the largest the API
would allow. A 402 means the daily budget is spent and is not retried.
"""

import argparse
import asyncio
import sys

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import get_settings
from app.db.session import dispose_engine, get_engine
from app.ingestion.spoonacular import DEFAULT_CUISINES, ingest_spoonacular


async def _run(pages: int) -> int:
    api_key = (get_settings().spoonacular_api_key or "").strip()
    if not api_key:
        print(
            "SPOONACULAR_API_KEY is not set. Create one at spoonacular.com/food-api "
            "and put it in .env (scripts/check_keys.py confirms it loads), then re-run.",
            file=sys.stderr,
        )
        return 1

    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        written = await ingest_spoonacular(session, api_key=api_key, pages=pages)
        await session.commit()
    await dispose_engine()

    # Does not claim every cuisine succeeded: individual searches can be skipped
    # and each one is logged as a warning above.
    print(
        f"Ingested {written} recipes from Spoonacular "
        f"(attempted {len(DEFAULT_CUISINES)} cuisines x {pages} page(s); "
        f"any skipped cuisines are logged above)."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest recipes from Spoonacular.")
    parser.add_argument(
        "--pages",
        type=int,
        default=1,
        help="Pages per cuisine (20 recipes each). Default 1, to stay inside the free tier.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.pages)))


if __name__ == "__main__":
    main()
