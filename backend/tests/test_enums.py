"""The enums are the wire contract in docs/API_SPEC.md, so they are asserted, not assumed."""

from sqlalchemy import Column, Integer, MetaData, Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app.db.base import Base
from app.models.enums import Domain, EventSource, MoodTag, Rating, RecFeedback, enum_column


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


def test_enum_column_emits_check_constraint():
    # ADR-0011: enforcement must live in the database. Enums use VARCHAR + CHECK,
    # not native Postgres ENUM. This test verifies the CHECK is actually emitted
    # — `create_constraint=True` is required in SQLAlchemy 2.0 and must not be
    # removed without updating this test.
    metadata = MetaData(naming_convention=Base.metadata.naming_convention)
    test_table = Table(
        "test_enum_table",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("domain", enum_column(Domain, "domain")),
    )
    # Compile DDL under PostgreSQL dialect to verify CHECK is emitted.
    ddl = str(CreateTable(test_table).compile(dialect=postgresql.dialect()))
    # Verify CHECK constraint is present with domain's literal values.
    assert "CHECK" in ddl
    assert "movie" in ddl
    assert "music" in ddl
    assert "book" in ddl
    assert "restaurant" in ddl
    assert "recipe" in ddl
