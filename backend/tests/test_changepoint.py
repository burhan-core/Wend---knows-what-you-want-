"""Phase 2: Bayesian online changepoint detection.

The algorithm is Adams & MacKay (2007). These tests are about the two things that
actually matter for the product: it fires when the user genuinely changed, and it
does not fire on noise - because a drift panel that cries wolf is worse than no
drift panel at all.
"""

import numpy as np
import pytest

from app.services.changepoint import (
    DEFAULT_HAZARD_RATE,
    detect_changepoints,
    run_length_posterior,
)


def series(*segments: tuple[int, float, float], dims: int = 4, seed: int = 0) -> np.ndarray:
    """Concatenated Gaussian segments: (n, mean, sd) each."""
    rng = np.random.default_rng(seed)
    blocks = [rng.normal(loc=mean, scale=sd, size=(count, dims)) for count, mean, sd in segments]
    return np.vstack(blocks)


class TestRunLengthPosterior:
    def test_it_returns_one_row_per_observation(self):
        posterior = run_length_posterior(series((20, 0.0, 1.0)))
        assert posterior.shape[0] == 20

    def test_each_row_is_a_distribution(self):
        posterior = run_length_posterior(series((30, 0.0, 1.0)))
        assert np.allclose(posterior.sum(axis=1), 1.0)

    def test_run_length_cannot_exceed_elapsed_time(self):
        """P(run length > t) must be exactly zero at time t, or the model is
        claiming evidence from before the series started."""
        posterior = run_length_posterior(series((15, 0.0, 1.0)))
        for t in range(15):
            assert posterior[t, t + 2 :].sum() == pytest.approx(0.0, abs=1e-12)

    def test_a_stable_series_grows_its_run_length(self):
        posterior = run_length_posterior(series((60, 0.0, 1.0)))
        assert int(posterior[-1].argmax()) > 30

    def test_a_shift_collapses_the_run_length(self):
        posterior = run_length_posterior(series((40, 0.0, 1.0), (40, 6.0, 1.0)))
        before = int(posterior[38].argmax())
        after = int(posterior[45].argmax())
        assert after < before

    def test_an_empty_series_is_handled(self):
        assert run_length_posterior(np.empty((0, 4))).shape == (0, 1)


class TestDetectChangepoints:
    def test_a_stable_series_has_no_changepoints(self):
        """The false-positive case. A drift panel that fires on noise is worse
        than one that never fires."""
        assert detect_changepoints(series((80, 0.0, 1.0))) == []

    def test_a_clear_shift_is_detected(self):
        found = detect_changepoints(series((40, 0.0, 1.0), (40, 8.0, 1.0)))
        assert len(found) == 1

    def test_the_changepoint_lands_near_the_true_boundary(self):
        found = detect_changepoints(series((40, 0.0, 1.0), (40, 8.0, 1.0)))
        assert abs(found[0].index - 40) <= 5

    def test_two_shifts_are_both_detected(self):
        found = detect_changepoints(series((30, 0.0, 1.0), (30, 8.0, 1.0), (30, -8.0, 1.0)))
        assert len(found) == 2

    def test_reported_probabilities_are_probabilities(self):
        found = detect_changepoints(series((40, 0.0, 1.0), (40, 8.0, 1.0)))
        assert all(0.0 <= point.probability <= 1.0 for point in found)

    def test_changepoints_are_returned_in_time_order(self):
        found = detect_changepoints(series((30, 0.0, 1.0), (30, 8.0, 1.0), (30, -8.0, 1.0)))
        assert [point.index for point in found] == sorted(point.index for point in found)

    def test_a_tiny_shift_relative_to_noise_is_not_a_changepoint(self):
        """Someone whose taste wobbles has not changed their taste."""
        assert detect_changepoints(series((50, 0.0, 3.0), (50, 0.4, 3.0))) == []

    def test_a_short_series_never_fires(self):
        """Three logs are not evidence of anything, and a first-week false
        positive is the worst possible first impression for the drift panel."""
        for length in range(0, 8):
            assert detect_changepoints(series((length, 0.0, 1.0))) == []

    def test_raising_the_threshold_makes_it_more_conservative(self):
        data = series((40, 0.0, 1.0), (40, 4.0, 1.0))
        permissive = detect_changepoints(data, threshold=0.2)
        strict = detect_changepoints(data, threshold=0.95)
        assert len(strict) <= len(permissive)

    def test_the_default_hazard_rate_is_a_documented_prior(self):
        """It encodes "how often does a person's taste actually change" and is a
        guess, so it must at least be a legible one."""
        assert 0.0 < DEFAULT_HAZARD_RATE < 0.1

    def test_detection_is_deterministic(self):
        """The drift panel must not change its story between two page loads."""
        data = series((40, 0.0, 1.0), (40, 8.0, 1.0))
        assert detect_changepoints(data) == detect_changepoints(data)

    def test_a_constant_series_does_not_divide_by_zero(self):
        """Zero variance is a real case: someone who logged the same item twice."""
        assert detect_changepoints(np.zeros((40, 4))) == []

    def test_it_scales_to_a_realistic_history_without_blowing_up(self):
        """Naive BOCPD is O(t^2) in both time and memory; a heavy user with a
        thousand events must not take the dashboard down."""
        found = detect_changepoints(series((500, 0.0, 1.0), (500, 6.0, 1.0)))
        assert len(found) == 1
