"""Ingest popular films from TMDB into the catalog (slice 1C).

Run from backend/ with the datastores up and TMDB_API_KEY set in .env:

    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_tmdb.py --pages 5

Deliberately a script, not a boot hook: the seed catalog runs at every dev boot
because it is bundled, offline and instant; a live upstream fetch is none of those
and would make `uvicorn --reload` slow and flaky and burn rate limit. Refreshing
from TMDB is an explicit act (and, later, the infra/ cron), never a side effect of
starting the server.
"""

import argparse
import asyncio
import sys

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import get_settings
from app.db.session import dispose_engine, get_engine
from app.ingestion.tmdb import ingest_tmdb


async def _run(pages: int) -> int:
    token = (get_settings().tmdb_api_key or "").strip()
    if not token:
        print(
            "TMDB_API_KEY is not set. Add your TMDB v4 Read Access Token to .env "
            "(see scripts/check_keys.py to confirm it is loaded), then re-run.",
            file=sys.stderr,
        )
        return 1

    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        written = await ingest_tmdb(session, token=token, pages=pages)
        await session.commit()
    await dispose_engine()
    print(f"Ingested {written} films from TMDB across {pages} page(s).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest popular films from TMDB.")
    parser.add_argument(
        "--pages",
        type=int,
        default=5,
        help="TMDB pages to walk (20 films each). Default 5 = up to 100 films.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.pages)))


if __name__ == "__main__":
    main()
