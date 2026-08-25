"""Ingest restaurants from Google Places into the catalog (slice 1C, restaurants).

Run from backend/ with the datastores up and GOOGLE_PLACES_API_KEY set in .env:

    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_googleplaces.py
    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_googleplaces.py \
        --location "Ponnani, Kerala, India"

Defaults to a spread of Indian and Kuwaiti locations, small towns included. Pass
`--location` (repeatable) to ingest somewhere else.

Worth re-running periodically: Google's terms permit storing `place.id` indefinitely
but not the rest of the content beyond 30 days, and re-running updates rows in place
rather than duplicating them (ADR-0021).
"""

import argparse
import asyncio
import sys

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import get_settings
from app.db.session import dispose_engine, get_engine
from app.ingestion.googleplaces import DEFAULT_LOCATIONS, ingest_google_places


async def _run(locations: list[str], pages: int) -> int:
    settings = get_settings()
    api_key = (settings.google_places_api_key or "").strip()
    if not api_key:
        print(
            "GOOGLE_PLACES_API_KEY is not set. In the Google Cloud console enable "
            '"Places API (New)", then create (or unrestrict) an API key that allows '
            "it, and put the key in .env. scripts/check_keys.py confirms it loads.",
            file=sys.stderr,
        )
        return 1

    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        written = await ingest_google_places(
            session, api_key=api_key, locations=locations, pages=pages
        )
        await session.commit()
    await dispose_engine()
    print(f"Ingested {written} restaurants across {len(locations)} location(s).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest restaurants from Google Places.")
    parser.add_argument(
        "--location",
        action="append",
        dest="locations",
        help="A place to search, e.g. 'Ponnani, Kerala, India'. Repeatable. "
        "Defaults to a spread of Indian and Kuwaiti locations.",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=2,
        help="Pages per location (20 places each). Default 2 = up to ~40 per location.",
    )
    args = parser.parse_args()
    locations = args.locations or list(DEFAULT_LOCATIONS)
    raise SystemExit(asyncio.run(_run(locations, args.pages)))


if __name__ == "__main__":
    main()
