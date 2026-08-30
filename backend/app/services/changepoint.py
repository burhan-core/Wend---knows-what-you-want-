"""Bayesian online changepoint detection (Adams & MacKay, 2007).

ARCHITECTURE.md's Phase 2: BOCPD over the taste-vector time series, to tell a
genuine change in taste from ordinary noise and adapt only to the former.

**What the detector actually runs on, and why it is not the taste vector.**
ADR-0010 requires seed events to be excluded from the series, and the obvious
reading is to run BOCPD directly on the taste-vector trajectory. That would be a
statistical mistake. The taste vector is a running weighted combination of
everything rated so far, so consecutive values are heavily autocorrelated and its
step size shrinks mechanically as the event count grows - and BOCPD assumes
observations are i.i.d. *within* a regime. Fed a smoothed series it reports
changepoints that are artifacts of the smoothing, and it grows steadily less
sensitive the longer someone uses the product, which is precisely backwards.

So the detector runs on the sequence of *item embeddings the user actually rated*
- one i.i.d.-ish draw per event from whatever they are into at the time. A
changepoint in that series means "they started liking different things", which is
the question being asked. The taste-vector trajectory is still what the drift
panel draws; it is a visualization, not the test statistic.

**Model.** Each observation is a vector, reduced to a handful of dimensions
upstream. Dimensions are treated as independent with a Normal-Inverse-Gamma
conjugate prior, giving a Student-t posterior predictive per dimension. Full
covariance would be better specified and worse behaved: a user with thirty events
cannot support a 768x768 - or even an 8x8 - covariance estimate, and the model
would spend its evidence fitting correlations rather than detecting shifts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

# P(a changepoint at any given event), i.e. the prior belief that this is the
# event where taste turned. 1/60 says "people meaningfully change what they are
# into about once every sixty logged experiences". Like ADR-0010's k = 15 this is
# a guess, and like that one it is a single constant with a clear meaning, so it
# can be tuned against synthetic personas rather than argued about.
DEFAULT_HAZARD_RATE = 1.0 / 60.0

# Below this, "the run length collapsed" is indistinguishable from the detector
# still warming up.
MIN_OBSERVATIONS = 8

# How much posterior mass on "run length ~ 0" counts as a changepoint. High on
# purpose: a false positive tells the user they have changed when they have not,
# which is a worse product failure than missing a real shift by a few events.
DEFAULT_THRESHOLD = 0.5

# Naive BOCPD keeps a run-length distribution that grows by one every step, so it
# is O(t^2) in time and memory. Truncating to the most recent K run lengths keeps
# it O(tK) and changes nothing that matters: mass on run lengths beyond a few
# hundred has no bearing on whether *this* observation started a new regime.
MAX_RUN_LENGTH = 300

# Prior strength. kappa and alpha near 1 keep the prior weak enough that a
# genuine shift is not argued away, while still being proper.
PRIOR_KAPPA = 1.0
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0


@dataclass(frozen=True)
class Changepoint:
    index: int
    probability: float


def _student_t_logpdf(
    x: np.ndarray, mu: np.ndarray, kappa: np.ndarray, alpha: np.ndarray, beta: np.ndarray
) -> np.ndarray:
    """Log posterior predictive of a Normal-Inverse-Gamma model, summed over dims.

    Returns one log-density per run length. Computed in log space throughout:
    with a few hundred run lengths and several dimensions, the product of
    densities underflows to exactly zero in linear space, and the run-length
    posterior then normalizes 0/0 into NaN a few dozen observations in.
    """
    nu = 2.0 * alpha
    scale_squared = beta * (kappa + 1.0) / (alpha * kappa)
    deviation = (x - mu) ** 2 / scale_squared

    log_density = (
        gammaln((nu + 1.0) / 2.0)
        - gammaln(nu / 2.0)
        - 0.5 * np.log(np.pi * nu * scale_squared)
        - (nu + 1.0) / 2.0 * np.log1p(deviation / nu)
    )
    return log_density.sum(axis=1)


# Consistency constant: for Gaussian data, median|x_t - x_{t-1}| = sqrt(2) * 0.6745 * sigma.
_MEDIAN_DIFF_TO_SIGMA = 0.9539


def _robust_scale(observations: np.ndarray) -> np.ndarray:
    """Per-dimension estimate of the *within-regime* noise level.

    Why this is needed at all: the Normal-Inverse-Gamma prior below is written
    for unit-variance data (beta/alpha = 1), but real input here is whatever
    scale PCA of a 768-dim embedding happens to produce - typically around 0.03.
    On that scale a shift of twenty within-regime standard deviations is only
    *0.6 prior* standard deviations, and the detector correctly concludes nothing
    surprising happened, on entirely the wrong scale. Standardizing first is what
    makes the prior mean what it says.

    Why the median of consecutive differences and not the standard deviation:
    the standard deviation of the whole series is inflated by the very shift
    being detected, so using it would shrink the signal in proportion to its own
    size - the bigger the change in taste, the less detectable it becomes. The
    median absolute consecutive difference is robust to a single large jump and
    estimates local noise instead.
    """
    if len(observations) < 2:
        return np.ones(observations.shape[1])
    sigma = np.median(np.abs(np.diff(observations, axis=0)), axis=0) / _MEDIAN_DIFF_TO_SIGMA
    # A dimension that never moves (a constant series, or a user who logged the
    # same item repeatedly) has no scale to estimate. Fall back rather than
    # divide by zero.
    sigma = np.where(sigma > 1e-12, sigma, observations.std(axis=0))
    return np.where(sigma > 1e-12, sigma, 1.0)


def run_length_posterior(
    observations: np.ndarray,
    hazard_rate: float = DEFAULT_HAZARD_RATE,
    max_run_length: int = MAX_RUN_LENGTH,
) -> np.ndarray:
    """P(run length | observations up to t), one row per observation.

    Row t has the distribution after seeing observation t; column r is the
    probability that the current regime began r observations ago.
    """
    observations = np.asarray(observations, dtype=float)
    if observations.ndim == 1:
        observations = observations[:, None]
    total, dims = observations.shape
    if total == 0:
        return np.zeros((0, 1))

    # Standardize so the unit-variance prior below is commensurate with the data.
    observations = observations / _robust_scale(observations)

    width = min(total, max_run_length) + 1
    posterior = np.zeros((total, total + 1))

    # Sufficient statistics, one row per live run length.
    mu = np.zeros((1, dims))
    kappa = np.full((1, dims), PRIOR_KAPPA)
    alpha = np.full((1, dims), PRIOR_ALPHA)
    beta = np.full((1, dims), PRIOR_BETA)

    # Current run-length distribution: before any data, the run length is 0.
    current = np.array([1.0])

    for t in range(total):
        x = observations[t][None, :]
        predictive = np.exp(_student_t_logpdf(x, mu, kappa, alpha, beta))

        # Growth: this observation continues the current regime.
        growth = current * predictive * (1.0 - hazard_rate)
        # Changepoint: this observation begins a new one.
        changepoint = float(np.sum(current * predictive * hazard_rate))

        updated = np.empty(len(current) + 1)
        updated[0] = changepoint
        updated[1:] = growth

        total_mass = updated.sum()
        if total_mass <= 0.0 or not np.isfinite(total_mass):
            # Every hypothesis assigned this observation zero density - possible
            # with a degenerate (zero-variance) series. Restart rather than
            # propagate NaN: a detector that returns garbage is worse than one
            # that admits it lost the thread.
            updated = np.zeros_like(updated)
            updated[0] = 1.0
            total_mass = 1.0
        updated /= total_mass

        # Posterior updates, prepended with the fresh prior for run length 0.
        new_mu = np.vstack([np.zeros((1, dims)), (kappa * mu + x) / (kappa + 1.0)])
        new_kappa = np.vstack([np.full((1, dims), PRIOR_KAPPA), kappa + 1.0])
        new_alpha = np.vstack([np.full((1, dims), PRIOR_ALPHA), alpha + 0.5])
        new_beta = np.vstack(
            [
                np.full((1, dims), PRIOR_BETA),
                beta + (kappa * (x - mu) ** 2) / (2.0 * (kappa + 1.0)),
            ]
        )

        if len(updated) > width:
            # Drop the oldest run lengths and put their mass back on the longest
            # surviving one, so the distribution stays normalized rather than
            # quietly leaking probability every step.
            spill = updated[width:].sum()
            updated = updated[:width].copy()
            updated[-1] += spill
            new_mu, new_kappa = new_mu[:width], new_kappa[:width]
            new_alpha, new_beta = new_alpha[:width], new_beta[:width]

        posterior[t, : len(updated)] = updated
        current = updated
        mu, kappa, alpha, beta = new_mu, new_kappa, new_alpha, new_beta

    return posterior


def detect_changepoints(
    observations: np.ndarray,
    hazard_rate: float = DEFAULT_HAZARD_RATE,
    threshold: float = DEFAULT_THRESHOLD,
    min_observations: int = MIN_OBSERVATIONS,
) -> list[Changepoint]:
    """Indices where the regime probably changed, in time order.

    A changepoint is reported when the posterior puts more than `threshold` mass
    on the regime having just begun. Consecutive flagged observations collapse
    into one event: BOCPD stays uncertain for several steps after a real shift,
    and reporting each of those as its own changepoint would tell the user their
    taste changed four times in a week.
    """
    observations = np.asarray(observations, dtype=float)
    if observations.ndim == 1:
        observations = observations[:, None]
    if len(observations) < min_observations:
        # Three logs are not evidence of anything, and a first-week false
        # positive is the worst possible first impression for the drift panel.
        return []

    posterior = run_length_posterior(observations, hazard_rate=hazard_rate)
    # Mass on "the regime began at this observation or the one before it". Purely
    # run-length-zero is too brittle: BOCPD often splits its belief between the
    # exact event and its neighbour.
    fresh = posterior[:, 0] + posterior[:, 1]

    found: list[Changepoint] = []
    in_run = False
    for index in range(min_observations, len(observations)):
        if fresh[index] > threshold:
            if not in_run:
                found.append(Changepoint(index=int(index), probability=float(fresh[index])))
                in_run = True
            elif fresh[index] > found[-1].probability:
                # Same shift, better-supported estimate of where it happened.
                found[-1] = Changepoint(index=int(index), probability=float(fresh[index]))
        else:
            in_run = False

    return found
