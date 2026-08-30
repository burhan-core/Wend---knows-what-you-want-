"""Ingest albums from MusicBrainz into the catalog (slice 1C, music domain).

Run from backend/ with the datastores up (no API key needed - MusicBrainz is free
and unauthenticated):

    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_musicbrainz.py --pages 2

MusicBrainz requires a descriptive User-Agent and permits one request per second, so
a multi-genre, multi-page run deliberately takes a little while. That pacing is the
client's job; this script just wires it to the database. Like the other ingests it is
an explicit act, never a boot hook.
"""

import argparse
import asyncio

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db.session import dispose_engine, get_engine
from app.ingestion.musicbrainz import DEFAULT_QUERIES, ingest_musicbrainz

# MusicBrainz asks that the User-Agent identify the application and, ideally, a way to
# contact its author. This is the project's; change the contact if you fork it.
USER_AGENT = "Wend/0.1.0 ( https://github.com/wend-taste/wend )"


async def _run(pages: int) -> int:
    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        written = await ingest_musicbrainz(session, user_agent=USER_AGENT, pages=pages)
        await session.commit()
    await dispose_engine()
    # See the Google Books ingest for why this does not claim every genre succeeded:
    # individual queries can be skipped after a 503, and each is logged above.
    print(
        f"Ingested {written} albums from MusicBrainz "
        f"(attempted {len(DEFAULT_QUERIES)} genres x {pages} page(s); "
        f"any skipped genres are logged above)."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest albums from MusicBrainz.")
    parser.add_argument(
        "--pages",
        type=int,
        default=2,
        help="Pages per genre to walk (25 albums each). Default 2 = up to ~50 per genre.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.pages)))


if __name__ == "__main__":
    main()
