"""Ingest new-release albums from Spotify into the catalog (slice 1C).

Run from backend/ with the datastores up and SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET
set in .env:

    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_spotify.py --pages 5

Needs the *Client ID and Client Secret* from developer.spotify.com/dashboard, not
a user access token from the console - see app/ingestion/spotify.py for why. Like
the TMDB ingest, this is an explicit act, never a boot hook.
"""

import argparse
import asyncio
import sys

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import get_settings
from app.db.session import dispose_engine, get_engine
from app.ingestion.spotify import ingest_spotify


async def _run(pages: int) -> int:
    settings = get_settings()
    client_id = (settings.spotify_client_id or "").strip()
    client_secret = (settings.spotify_client_secret or "").strip()
    if not (client_id and client_secret):
        print(
            "SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET must both be set. Copy them "
            "from developer.spotify.com/dashboard -> your app -> Settings into .env "
            "(scripts/check_keys.py confirms they load), then re-run.",
            file=sys.stderr,
        )
        return 1

    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        written = await ingest_spotify(
            session, client_id=client_id, client_secret=client_secret, pages=pages
        )
        await session.commit()
    await dispose_engine()
    print(f"Ingested {written} albums from Spotify across {pages} page(s).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest new-release albums from Spotify.")
    parser.add_argument(
        "--pages",
        type=int,
        default=5,
        help="Pages of new releases to walk (20 albums each). Default 5 = up to 100 albums.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.pages)))


if __name__ == "__main__":
    main()
