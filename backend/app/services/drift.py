"""The drift panel: the taste trajectory, its changepoints, and the active mode.

Ties Phase 2 together. Three separate questions, deliberately answered by three
different things:

- **Where has the user been?** The taste vector recomputed after each event, in
  time order, projected to 2D. A trajectory, drawn.
- **Did they actually change?** BOCPD over the *observations* (the item
  embeddings they rated), not over that trajectory - see the module docstring in
  changepoint.py for why running it on a running average is a statistical error.
- **Which mode are they in now?** The nearest k-means centroid to recent activity.

ADR-0010 excludes seed events from all three. Onboarding picks land at t=0 in a
burst, and to a changepoint detector that burst is the largest discontinuity in
the series - an artifact of the signup form, presented to the user as a discovery
about their taste, and it would fire on every account on day one.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sklearn.decomposition import PCA
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.vector_store import VectorStore
from app.models import Event, Item
from app.models.enums import EventSource
from app.services.changepoint import detect_changepoints
from app.services.clusters import active_cluster, fit_taste_modes
from app.services.taste_vector import RATING_WEIGHTS

# How many dimensions BOCPD sees. 768 raw would give the model far more free
# parameters than a user has events, and it would spend its evidence explaining
# directions nobody moved in. 8 keeps the dominant variation while staying
# estimable from a few dozen observations.
DETECTION_DIMS = 8

# "Recent" for deciding which mode the user is currently in.
RECENT_WINDOW = 10

PROJECTION = "pca"


@dataclass(frozen=True)
class DriftPoint:
    t: datetime
    x: float
    y: float
    is_changepoint: bool


@dataclass(frozen=True)
class DriftChangepoint:
    t: datetime
    probability: float
    summary: str


@dataclass(frozen=True)
class Drift:
    projection: str
    points: list[DriftPoint]
    changepoints: list[DriftChangepoint]
    active_cluster: int
    cluster_count: int

    @property
    def detected(self) -> bool:
        return bool(self.changepoints)

    @property
    def last_changepoint_at(self) -> datetime | None:
        return self.changepoints[-1].t if self.changepoints else None


def _reduce(observations: np.ndarray, dims: int) -> np.ndarray:
    """PCA down to `dims`, or fewer if the data cannot support that many."""
    components = min(dims, observations.shape[0], observations.shape[1])
    if components < 1:
        return observations
    return PCA(n_components=components, random_state=0).fit_transform(observations)


def _trajectory(observations: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The taste vector after each event, recomputed cumulatively.

    Mirrors compute_taste_vector: a weighted sum, normalized to a direction.
    Recomputed here rather than reusing that function because this needs every
    intermediate value, and calling it once per event would be O(n) database
    round trips to rebuild state it already has in memory.
    """
    running = np.cumsum(observations * weights[:, None], axis=0)
    norms = np.linalg.norm(running, axis=1, keepdims=True)
    # A prefix whose signals exactly cancel has no direction; leave it at the
    # origin rather than dividing by zero and drawing a NaN.
    norms[norms < 1e-9] = 1.0
    return running / norms


def _summarize(events: list[Event], index: int, titles: dict[uuid.UUID, str]) -> str:
    """A one-line description of what changed.

    Derived, not generated (ADR-0006). The honest thing the system knows is which
    item sits at the shift and which domain drove it, so it says that. The LLM
    can phrase it more gracefully later; it must not be the thing that decides it.
    """
    event = events[index]
    title = titles.get(event.item_id)
    domain = event.domain.value
    if title is None:
        return f"Your {domain} taste shifted."
    return f"Your taste shifted around {title}."


async def compute_drift(
    session: AsyncSession,
    user_id: uuid.UUID,
    store: VectorStore | None = None,
) -> Drift:
    """Everything behind GET /api/v1/taste/drift, for one user."""
    store = store or VectorStore()

    events = (
        await session.scalars(
            select(Event)
            .where(Event.user_id == user_id, Event.source != EventSource.SEED)
            .order_by(Event.timestamp, Event.event_id)
        )
    ).all()

    vectors = await store.fetch_vectors([event.item_id for event in events])
    usable = [
        event
        for event in events
        if vectors.get(event.item_id) is not None and RATING_WEIGHTS[event.rating] != 0.0
    ]
    if not usable:
        # Returns an empty points array rather than an error when there is not
        # yet enough history (docs/API_SPEC.md).
        return Drift(PROJECTION, [], [], active_cluster=0, cluster_count=0)

    observations = np.array([vectors[event.item_id] for event in usable], dtype=float)
    weights = np.array([RATING_WEIGHTS[event.rating] for event in usable], dtype=float)

    # Detection runs on what the user rated; the drawn trajectory is the taste
    # vector. Two different series answering two different questions.
    reduced = _reduce(observations, DETECTION_DIMS)
    found = detect_changepoints(reduced)
    changepoint_indices = {point.index for point in found}

    trajectory = _trajectory(observations, weights)
    projected = _reduce(trajectory, 2)
    if projected.shape[1] < 2:
        # One event, or a degenerate trajectory: pad so the client always gets
        # (x, y) and never has to branch on dimensionality.
        projected = np.pad(projected, ((0, 0), (0, 2 - projected.shape[1])))

    points = [
        DriftPoint(
            t=event.timestamp,
            x=float(projected[index][0]),
            y=float(projected[index][1]),
            is_changepoint=index in changepoint_indices,
        )
        for index, event in enumerate(usable)
    ]

    titles = dict(
        (row.item_id, row.title)
        for row in await session.scalars(
            select(Item).where(Item.item_id.in_([event.item_id for event in usable]))
        )
    )
    changepoints = [
        DriftChangepoint(
            t=usable[point.index].timestamp,
            probability=point.probability,
            summary=_summarize(usable, point.index, titles),
        )
        for point in found
    ]

    modes = fit_taste_modes(reduced)
    return Drift(
        projection=PROJECTION,
        points=points,
        changepoints=changepoints,
        active_cluster=active_cluster(modes, reduced[-RECENT_WINDOW:]),
        cluster_count=modes.count if modes else 0,
    )
