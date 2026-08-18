"""The five enums from docs/DATA_MODEL.md — the single source of truth.

Stored as VARCHAR + CHECK rather than native Postgres ENUM types (ADR-0011), so
that enforcement lives in the database while values stay cheap to evolve.
"""

from enum import Enum

from sqlalchemy import Enum as SAEnum


class Domain(str, Enum):
    MOVIE = "movie"
    MUSIC = "music"
    BOOK = "book"
    RESTAURANT = "restaurant"
    RECIPE = "recipe"


class Rating(str, Enum):
    LOVED = "loved"
    LIKED = "liked"
    NEUTRAL = "neutral"
    DISLIKED = "disliked"


class MoodTag(str, Enum):
    COZY = "cozy"
    ENERGETIC = "energetic"
    MELANCHOLIC = "melancholic"
    ADVENTUROUS = "adventurous"
    CALM = "calm"


class EventSource(str, Enum):
    MANUAL = "manual"
    IMPORT = "import"
    SEED = "seed"


class RecFeedback(str, Enum):
    LIKE = "like"
    DISLIKE = "dislike"
    SKIP = "skip"


def enum_column(enum_cls: type[Enum], name: str) -> SAEnum:
    """A VARCHAR + CHECK column for `enum_cls`.

    Three arguments are load-bearing; removing any silently breaks enforcement:

    - `native_enum=False`: VARCHAR + CHECK rather than native Postgres ENUM,
      so values stay cheap to evolve (ADR-0011).
    - `create_constraint=True`: SQLAlchemy 2.0 defaults to False; without it,
      the CHECK constraint is never emitted, leaving raw-SQL writers free to
      insert invented values.
    - `values_callable`: Without it SQLAlchemy persists the Python member *name*
      (`LOVED`) rather than its value (`loved`), and the wire contract in
      docs/API_SPEC.md silently stops matching what is stored.
    """
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        values_callable=lambda cls: [member.value for member in cls],
        validate_strings=True,
    )
