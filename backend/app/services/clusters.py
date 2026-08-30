"""Taste modes: k-means into 2-4 centroids rather than one blended vector.

ARCHITECTURE.md's Phase 2, second half. The premise is that one average is the
wrong summary of a person. Someone who watches demanding films alone on weeknights
and comfort films with family on Sundays does not have one taste sitting halfway
between the two - the midpoint is a place they never go, and recommending from it
serves neither mode.

Centroids live in `users.taste_cluster_centroids` (JSONB, null until Phase 2).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import User

# ARCHITECTURE.md says 2-4 modes. The upper bound is a product decision, not a
# statistical one: five "sides" of a person is past the point where a user can
# recognise themselves in the split, and each extra mode divides the same events
# into thinner evidence.
MIN_CLUSTERS = 2
MAX_CLUSTERS = 4

# Below this, k-means is partitioning noise. With ten events and four clusters
# some centroid is the average of two things.
MIN_EVENTS_FOR_CLUSTERING = 12

# Silhouette below this means the split is not real. Reporting "you have three
# modes" about a user who has one is a confident lie, so the honest outcome is a
# single mode - which is exactly the Phase 1 taste vector.
#
# 0.45 is measured, not guessed. k-means always returns *a* partition, and on
# genuinely unimodal Gaussian data it reliably scores 0.19-0.23 here - so any
# threshold below about 0.25 is underneath the noise floor and would report
# spurious modes for every user. Well-separated data scores above 0.9. 0.45 sits
# in the wide empty gap between the two, and is deliberately nearer the noise
# floor than the ceiling so that a real but modest split is not thrown away.
MIN_SILHOUETTE = 0.45

# k-means is seeded, not random: the drift panel must not tell a different story
# on two consecutive page loads.
RANDOM_STATE = 20260819


@dataclass(frozen=True)
class TasteModes:
    centroids: list[list[float]]
    labels: list[int]
    silhouette: float

    @property
    def count(self) -> int:
        return len(self.centroids)


def fit_taste_modes(observations: np.ndarray) -> TasteModes | None:
    """Split observations into 2-4 modes, or None if they are really just one.

    k is chosen by silhouette score rather than fixed, because the number of
    modes is a fact about the user and not a parameter of the product.
    """
    observations = np.asarray(observations, dtype=float)
    if len(observations) < MIN_EVENTS_FOR_CLUSTERING:
        return None

    best: TasteModes | None = None
    # Never propose more clusters than there are points to fill them.
    upper = min(MAX_CLUSTERS, len(observations) - 1)
    for k in range(MIN_CLUSTERS, upper + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(observations)
        if len(set(labels)) < k:
            # k-means collapsed a cluster; silhouette is undefined.
            continue
        score = float(silhouette_score(observations, labels))
        if best is None or score > best.silhouette:
            best = TasteModes(
                centroids=[centroid.tolist() for centroid in model.cluster_centers_],
                labels=[int(label) for label in labels],
                silhouette=score,
            )

    if best is None or best.silhouette < MIN_SILHOUETTE:
        return None
    return best


def active_cluster(modes: TasteModes | None, recent: np.ndarray) -> int:
    """Which mode the user is currently in: the centroid nearest recent activity.

    Zero when there are no modes, which is also what the API returns for a user
    who has not been clustered - the client renders "one mode" and "no modes yet"
    identically, and that is correct, because they mean the same thing to a reader.
    """
    if modes is None or len(recent) == 0:
        return 0
    centroids = np.asarray(modes.centroids, dtype=float)
    centre = np.asarray(recent, dtype=float).mean(axis=0)
    distances = np.linalg.norm(centroids - centre, axis=1)
    return int(distances.argmin())


async def store_taste_modes(
    session: AsyncSession, user_id: uuid.UUID, modes: TasteModes | None
) -> None:
    """Persist centroids on the user row. Null means "one mode", not "not computed".

    The distinction does not need a separate column: a user with too few events
    and a user whose events genuinely form one cluster should both be served from
    the single Phase 1 taste vector, so one representation for both is right.
    """
    user = await session.get(User, user_id)
    if user is None:
        return
    user.taste_cluster_centroids = (
        None if modes is None else {"k": modes.count, "centroids": modes.centroids}
    )
    await session.flush()
