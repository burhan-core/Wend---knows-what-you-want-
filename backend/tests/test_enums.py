"""The enums are the wire contract in docs/API_SPEC.md, so they are asserted, not assumed."""

from app.db.base import Base
from app.models.enums import Domain, EventSource, MoodTag, Rating, RecFeedback


def test_domain_values_match_the_data_model():
    assert [d.value for d in Domain] == ["movie", "music", "book", "restaurant", "recipe"]


def test_rating_values_match_the_data_model():
    assert [r.value for r in Rating] == ["loved", "liked", "neutral", "disliked"]


def test_mood_tag_values_match_the_data_model():
    # `null` in DATA_MODEL is column nullability, not a member.
    assert [m.value for m in MoodTag] == [
        "cozy",
        "energetic",
        "melancholic",
        "adventurous",
        "calm",
    ]


def test_event_source_includes_seed():
    # ADR-0010: onboarding picks are ordinary events marked at the source.
    assert [s.value for s in EventSource] == ["manual", "import", "seed"]


def test_rec_feedback_values_match_the_data_model():
    assert [f.value for f in RecFeedback] == ["like", "dislike", "skip"]


def test_metadata_has_a_naming_convention():
    # Set before the first migration: Alembic otherwise emits unnamed constraints,
    # and the first migration that alters one cannot name its target.
    convention = Base.metadata.naming_convention
    assert convention["ck"] == "ck_%(table_name)s_%(constraint_name)s"
    assert convention["pk"] == "pk_%(table_name)s"
