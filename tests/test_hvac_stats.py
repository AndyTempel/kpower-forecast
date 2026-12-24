"""Independent numerical and censored-likelihood regression checks."""

from threading import Event

import numpy as np
import pytest
from scipy.stats import norm

from kpower_forecast.hvac._stats import (
    censored_lognormal_aft,
    huber_regression,
    normal_logsf,
    normal_ppf,
    normal_sf,
)
from kpower_forecast.hvac.types import HvacCancelled, HvacTimeout


@pytest.fixture
def censored_process():
    """Generate a known AFT process and administrative 30-percent censoring."""
    rng = np.random.default_rng(921)
    x = np.column_stack([np.ones(16000), rng.normal(size=(16000, 2))])
    beta = np.array([2.5, 0.35, -0.2])
    duration = np.exp(x @ beta + 0.45 * rng.normal(size=len(x)))
    limit = np.quantile(duration, 0.7)
    return x, np.minimum(duration, limit), duration > limit, beta


def test_censored_aft_recovers_parameters_and_ignoring_censoring_is_biased(
    censored_process,
):
    x, duration, censored, truth = censored_process
    result = censored_lognormal_aft(x, duration, censored)
    naive = censored_lognormal_aft(x, duration, np.zeros(len(x), dtype=bool))
    assert result.converged
    np.testing.assert_allclose(result.coefficients, truth, rtol=0.05)
    assert result.sigma == pytest.approx(0.45, rel=0.05)
    assert abs(naive.coefficients[1] - truth[1]) > 0.05
    assert not result.coefficients.flags.writeable


def test_aft_offset_ridge_and_nonconvergence_are_explicit(censored_process):
    x, duration, censored, _ = censored_process
    offset = 0.3 * x[:, 1]
    adjusted = duration * np.exp(offset)
    base = censored_lognormal_aft(x, duration, censored)
    translated = censored_lognormal_aft(x, adjusted, censored, offset=offset)
    np.testing.assert_allclose(base.coefficients, translated.coefficients, atol=1e-7)
    shrunk = censored_lognormal_aft(x, duration, censored, ridge=[0, 1e7, 1e7])
    assert shrunk.converged and abs(shrunk.coefficients[1]) < 0.01
    assert not censored_lognormal_aft(x, duration, censored, max_iter=1).converged


@pytest.fixture
def clustered_recent_censoring():
    """Idle spells shaped like a live site's: recent ones cut at 24-25 minutes.

    Recency weights, a sparse sun column and ridge penalties as in the cycle fit.
    The likelihood is not concave at the least-squares start, which once gave a
    giant Newton step and a reported non-convergence.
    """
    rng = np.random.default_rng(97)
    n = 560
    age_days = rng.uniform(0, 28, n)
    weights = 0.5 ** (age_days / 3.0)
    outdoor = rng.uniform(-10, 12, n)
    sun = np.where(rng.random(n) < 0.37, rng.uniform(0, 0.35, n), 0.0)
    mode = (rng.random(n) < 0.045).astype(float)
    prev_run = np.log(rng.uniform(7, 150, n))
    x = np.column_stack([np.ones(n), outdoor, sun, mode, prev_run])
    duration = np.exp(
        3.1
        + 0.02 * outdoor
        - 0.05 * (prev_run - prev_run.mean())
        + 0.3 * rng.normal(size=n)
    )
    cut = np.where(
        (age_days < 4) & (rng.random(n) < 0.85), rng.uniform(24, 25.5, n), np.inf
    )
    cut = np.where(rng.random(n) < 0.06, rng.uniform(1, 2.5, n), cut)
    censored = duration > cut
    observed = np.maximum(np.minimum(duration, cut), 1.0)
    return x, observed, censored, weights / weights.mean()


def test_aft_converges_where_the_start_has_negative_curvature(
    clustered_recent_censoring,
):
    x, duration, censored, weights = clustered_recent_censoring
    result = censored_lognormal_aft(
        x,
        duration,
        censored,
        ridge=[0.0, 0.0, 0.5, 2.0, 0.5],
        weights=weights,
    )
    assert result.converged
    assert result.coefficients[1] == pytest.approx(0.02, abs=0.01)
    assert result.sigma == pytest.approx(0.3, rel=0.15)


def test_normal_probabilities_and_extreme_survival_match_independent_reference():
    z = np.linspace(-10, 10, 1001)
    np.testing.assert_allclose(normal_sf(-z), norm.cdf(z), atol=7.5e-8, rtol=0)
    p = np.r_[np.geomspace(1e-12, 0.01, 30), np.linspace(0.02, 0.98, 50), 1 - 1e-12]
    np.testing.assert_allclose(normal_ppf(p), norm.ppf(p), atol=1e-8, rtol=0)
    tail = np.array([0.0, 5.0, 10.0, 40.0])
    np.testing.assert_allclose(normal_logsf(tail), norm.logsf(tail), atol=2e-5, rtol=0)


def test_robust_regression_ignores_outliers():
    x = np.column_stack([np.ones(100), np.linspace(-1, 1, 100)])
    y = 2 + 3 * x[:, 1]
    y[::10] += 100
    np.testing.assert_allclose(huber_regression(x, y), [2, 3], atol=1e-6)


def test_invalid_evidence_and_cooperative_cancellation_fail_loudly():
    with pytest.raises(ValueError):
        censored_lognormal_aft([[1], [1]], [1, 2], [True, True])
    with pytest.raises(ValueError):
        normal_ppf([0, 1])
    event = Event()
    event.set()
    with pytest.raises(HvacCancelled):
        censored_lognormal_aft([[1]], [1], [False], cancel=event)
    with pytest.raises(HvacTimeout):
        censored_lognormal_aft([[1]], [1], [False], deadline=0)


def test_offset_only_aft_estimates_scale_without_an_unidentified_intercept():
    rng = np.random.default_rng(45)
    durations = np.exp(2 + 0.4 * rng.normal(size=10000))
    result = censored_lognormal_aft(
        np.empty((len(durations), 0)),
        durations,
        np.zeros(len(durations), dtype=bool),
        offset=np.full(len(durations), 2.0),
    )
    assert result.converged and result.coefficients.size == 0
    assert result.sigma == pytest.approx(0.4, rel=0.03)


def test_conditional_lognormal_survives_extreme_ages_without_clipping_to_zero():
    from kpower_forecast.hvac._stats import conditional_lognormal

    rng = np.random.default_rng(12)
    result = conditional_lognormal(np.full(20000, np.log(45)), 0.4, 120.0, rng)
    ze = (np.log(120) - np.log(45)) / 0.4
    expected = np.exp(np.log(45) + 0.4 * norm.isf(0.5 * norm.sf(ze))) - 120
    assert np.median(result) == pytest.approx(expected, rel=0.04)
    extreme = conditional_lognormal(np.zeros(1000), 0.2, 1e9, rng)
    assert np.isfinite(extreme).all() and (extreme > 0).all()
