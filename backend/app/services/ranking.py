"""Ranking, behind the interface the Phase 0 re-ranker will arrive through.

ARCHITECTURE.md's Phase 1 is "ANN retrieval re-ranked by the Phase 0 artifact",
and the 1A design spec recorded the problem honestly: `ml/` is empty and ADR-0000
records no trained re-ranker, so slice 1F must either wait on Phase 0 training or
ship ranked by raw cosine with the re-ranker slotting in behind the same
interface later.

This is that second option, taken deliberately. `GET /api/v1/recommendations`
returns `model_version` precisely so that a client - or a screenshot in an
interview - can say which model produced a given ranking, and right now the
honest answer is that no learned model did.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from app.db.vector_store import SearchHit


@dataclass(frozen=True)
class RankedItem:
    hit: SearchHit
    score: float
    rank: int


class Ranker(Protocol):
    """What the recommendation service is allowed to assume about a ranker.

    Kept to a name and a pure function so the LightGBM artifact can replace this
    without the service above it learning anything about features or models.
    """

    @property
    def model_version(self) -> str: ...

    def rank(self, hits: list[SearchHit]) -> list[RankedItem]: ...


class CosineRanker:
    """Identity ranking: trust the ANN score and nothing else.

    Not a placeholder that pretends to be a model. It has no parameters, no
    training data, and no evaluation number, and its model_version says so, so
    that a ranking produced today is never mistaken later for one produced by the
    trained re-ranker.
    """

    model_version = "cosine_v0_untrained"

    def rank(self, hits: list[SearchHit]) -> list[RankedItem]:
        # Qdrant already returns hits in descending score order, but sorting here
        # rather than assuming it keeps this class honest as a Ranker: a real
        # re-ranker reorders, and the caller must never depend on retrieval order
        # surviving the ranking step.
        ordered = sorted(hits, key=lambda hit: hit.score, reverse=True)
        return [
            RankedItem(hit=hit, score=hit.score, rank=index + 1)
            for index, hit in enumerate(ordered)
        ]


def renumber(items: list[RankedItem]) -> list[RankedItem]:
    """Restate rank as position in this list.

    Needed wherever a ranked list is truncated or filtered after ranking: `rank`
    becomes training data for the bandit, and position bias is only interpretable
    if the number means the position the user actually saw.
    """
    return [replace(item, rank=index + 1) for index, item in enumerate(items)]
