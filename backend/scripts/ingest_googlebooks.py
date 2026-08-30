"""Ingest books from Google Books into the catalog (slice 1C, books domain).

Run from backend/ with the datastores up and GOOGLE_BOOKS_API_KEY set in .env:

    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/ingest_googlebooks.py --pages 2

Walks a spread of subject queries (fiction, science, history, ...) so the books
domain does not collapse onto one shelf. Like the other ingests it is an explicit
act, never a boot hook.
"""

import argparse
import asyncio
import sys

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import get_settings
from app.db.session import dispose_engine, get_engine
from app.ingestion.googlebooks import DEFAULT_QUERIES, ingest_google_books


async def _run(pages: int) -> int:
    settings = get_settings()
    api_key = (settings.google_books_api_key or "").strip()
    if not api_key:
        print(
            "GOOGLE_BOOKS_API_KEY is not set. Create one in the Google Cloud console "
            "(enable the Books API, then create an API key) and put it in .env "
            "(scripts/check_keys.py confirms it loads), then re-run.",
            file=sys.stderr,
        )
        return 1

    maker = async_sessionmaker(bind=get_engine(), expire_on_commit=False)
    async with maker() as session:
        written = await ingest_google_books(session, api_key=api_key, pages=pages)
        await session.commit()
    await dispose_engine()
    # Deliberately does not claim every subject succeeded: individual queries can
    # fail with a 503 and be skipped, and each one that does is logged as a warning
    # above. Saying "across N subjects" here would quietly overstate the run.
    print(
        f"Ingested {written} books from Google Books "
        f"(attempted {len(DEFAULT_QUERIES)} subjects x {pages} page(s); "
        f"any skipped subjects are logged above)."
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest books from Google Books.")
    parser.add_argument(
        "--pages",
        type=int,
        default=2,
        help="Pages per subject to walk (20 volumes each). Default 2 = up to ~40 per subject.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.pages)))


if __name__ == "__main__":
    main()
