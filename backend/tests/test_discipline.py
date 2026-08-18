"""ADR-0003: identity resolves in exactly one place, and stays that way.

This is a source scan rather than a runtime assertion because the property being
protected is architectural. It is the kind of rule that decays silently during a
refactor, which is precisely why it is not left to memory.
"""

import ast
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


_CURRENT_USER_NAMES = {"current_user", "current_user_id"}


def _module_level_assignment_targets(node: ast.Assign | ast.AnnAssign) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return node.targets
    return [node.target]


def test_no_module_defines_a_current_user_global():
    # The failure this prevents: a module-level CURRENT_USER that quietly makes
    # every service function single-user, which is invisible until the beta cohort.
    #
    # This parses each file and inspects only the module body's top-level
    # assignments (ast.Assign / ast.AnnAssign), rather than string-matching lines.
    # A line-prefix match is both too broad (it also fires on a `current_user = ...`
    # local variable inside a function or route handler, a legitimate pattern once
    # HTTP routes land) and too narrow (it misses annotated globals like
    # `current_user: UUID | None = None` and no-space forms like `current_user=None`).
    # Restricting the walk to `tree.body` gives real module-level scoping for free.
    offenders = []
    for path in _python_sources():
        rel = "app/" + path.relative_to(APP).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.Assign | ast.AnnAssign):
                continue
            for target in _module_level_assignment_targets(node):
                if isinstance(target, ast.Name) and target.id.lower() in _CURRENT_USER_NAMES:
                    offenders.append(f"{rel}:{node.lineno}")
    assert offenders == [], f"ADR-0003: no module-level current user. Found: {offenders}"


def test_get_current_user_exists_where_the_adr_says_it_does():
    source = (APP / "api" / "deps.py").read_text(encoding="utf-8")
    assert "async def get_current_user(" in source
