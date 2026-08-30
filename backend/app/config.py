"""Application configuration, loaded from environment (see .env.example)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    wend_env: str = "development"

    # Datastores
    database_url: str = "postgresql+asyncpg://wend:wend@localhost:5433/wend"
    vector_db_url: str = "http://localhost:6333"

    # External catalog APIs (unused until Phase 2)
    tmdb_api_key: str = ""
    spotify_client_id: str = ""
    spotify_client_secret: str = ""
    google_books_api_key: str = ""
    # Restaurants come from Google Places, not Yelp: Yelp barely covers India or
    # Kuwait (ADR-0021). Kept separate from the Books key because Places must be
    # enabled and billed on its own.
    google_places_api_key: str = ""
    # Recipes come from Spoonacular. Unlike restaurants, recipes are not
    # geographic - a biryani recipe is the same recipe anywhere - so the coverage
    # question here is cuisine breadth, not location (ADR-0022).
    spoonacular_api_key: str = ""

    # LLM: narrow use only, never the recommender
    anthropic_api_key: str = ""

    # v1 auth: seeded user + anonymous per-device cookie (docs/DECISIONS.md ADR-0003).
    # This is the ONLY place a user identity is hardcoded. Nothing below the
    # get_current_user() dependency may reference it.
    wend_seeded_user_id: str = "00000000-0000-0000-0000-000000000001"


@lru_cache
def get_settings() -> Settings:
    return Settings()
