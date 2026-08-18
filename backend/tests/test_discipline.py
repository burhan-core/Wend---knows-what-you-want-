"""ADR-0003: identity resolves in exactly one place, and stays that way.

This is a source scan rather than a runtime assertion because the property being
protected is architectural. It is the kind of rule that decays silently during a
refactor, which is precisely why it is not left to memory.
"""

from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"

# config.py declares the setting; seed.py provisions the row; deps.py is the single
# resolution point ADR-0003 describes. Nothing else may name it.
ALLOWED = {
    "app/config.py",
    "app/db/seed.py",
    "app/api/deps.py",
}

NEEDLES = ("wend_seeded_user_id", "WEND_SEEDED_USER_ID")


def _python_sources() -> list[Path]:
    return sorted(APP.rglob("*.py"))


def test_the_seeded_user_is_named_in_only_three_places():
    offenders = []
    for path in _python_sources():
        rel = "app/" + path.relative_to(APP).as_posix()
        if rel in ALLOWED:
            continue
        text = path.read_text(encoding="utf-8")
        if any(needle in text for needle in NEEDLES):
            offenders.append(rel)
    assert offenders == [], (
        "ADR-0003: the seeded user must not be referenced outside "
        f"{sorted(ALLOWED)}. Found in: {offenders}"
    )


def test_no_module_defines_a_current_user_global():
    # The failure this prevents: a module-level CURRENT_USER that quietly makes
    # every service function single-user, which is invisible until the beta cohort.
    offenders = []
    for path in _python_sources():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("CURRENT_USER", "current_user =", "CURRENT_USER_ID")):
                offenders.append(f"{path.name}:{lineno}")
    assert offenders == [], f"ADR-0003: no module-level current user. Found: {offenders}"


def test_get_current_user_exists_where_the_adr_says_it_does():
    source = (APP / "api" / "deps.py").read_text(encoding="utf-8")
    assert "async def get_current_user(" in source
