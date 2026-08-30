"""Report which catalog credentials are configured, without printing any of them.

Run from backend/:  PYTHONPATH=. ./.venv/Scripts/python.exe scripts/check_keys.py

Deliberately prints presence and length only. A secret that is echoed to a
terminal ends up in scrollback, in shell history if it was ever typed, and in
any transcript of the session - so the one thing this must never do is show the
value it is checking.
"""

from app.config import get_settings

# (label, attribute, what it unlocks)
CREDENTIALS = [
    ("TMDB_API_KEY", "tmdb_api_key", "films"),
    ("SPOTIFY_CLIENT_ID", "spotify_client_id", "music"),
    ("SPOTIFY_CLIENT_SECRET", "spotify_client_secret", "music"),
    ("GOOGLE_BOOKS_API_KEY", "google_books_api_key", "books"),
    ("GOOGLE_PLACES_API_KEY", "google_places_api_key", "restaurants"),
    ("SPOONACULAR_API_KEY", "spoonacular_api_key", "recipes"),
    ("ANTHROPIC_API_KEY", "anthropic_api_key", "LLM phrasing only, optional"),
]


def main() -> None:
    settings = get_settings()
    print(f"{'variable':<24} {'status':<10} {'length':<8} unlocks")
    print("-" * 68)
    for label, attribute, unlocks in CREDENTIALS:
        value = (getattr(settings, attribute, "") or "").strip()
        raw = getattr(settings, attribute, "") or ""
        if not value:
            status = "not set"
        elif raw != value:
            # The single most common .env mistake, and it fails at request time
            # with an opaque 401 rather than anywhere near its cause.
            status = "WHITESPACE"
        else:
            status = "set"
        print(f"{label:<24} {status:<10} {len(value):<8} {unlocks}")

    print()
    catalog = [a for _, a, _ in CREDENTIALS[:5]]
    ready = sum(1 for a in catalog if (getattr(settings, a, "") or "").strip())
    print(f"catalog credentials configured: {ready}/5")
    if ready == 0:
        print("Slice 1C stays blocked; the bundled catalog (ADR-0013) still works.")


if __name__ == "__main__":
    main()
