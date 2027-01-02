"""Orbit determination from noisy ranges: batch least squares and EKF (v0.2 checkpoint).

A two-body orbit (a = 7000 km, e = 0.01, i = 51.6 deg) is observed by three ground stations
on a rotating Earth. Every 60 s for 3000 s each station measures the range with Gaussian
noise of 10 m. This is a maths test: all stations measure at all times, even when the
Earth would block the line of sight.

The initial state is recovered by ``laskin.fit.least_squares`` and by
``laskin.filter.ExtendedKalmanFilter``. Both use automatic Jacobians, including through
the ODE propagation. A seeded Monte Carlo then checks that the errors agree with the
reported covariances:

* the summed normalized estimation error squared (NEES) over all runs is chi-squared with
  ``6 * runs`` degrees of freedom;
* the summed normalized innovation squared (NIS) of the EKF is chi-squared with one degree
  of freedom per range;
* the weighted residual sum of squares of the batch fit is chi-squared with
  ``m - 6`` degrees of freedom per run.

Each statistic must lie between the 0.05% and 99.95% quantiles, so a correct estimator
fails a check with probability 0.1% per statistic. The seed is fixed, so the outcome is
deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin import fit, stats
from laskin.diff import variables
from laskin.filter import ExtendedKalmanFilter, GaussianState, Measurement
from laskin.ode import DormandPrince853

Vec = NDArray[np.float64]

MU = 3.986004418e14  # m^3/s^2
EARTH_RADIUS = 6378137.0  # m
EARTH_RATE = 7.2921159e-5  # rad/s
SIGMA_RANGE = 10.0  # m
TIMES: Vec = np.arange(60.0, 3001.0, 60.0)  # s
STATION_LAT = np.radians([40.0, -30.0, 10.0])
STATION_LON = np.radians([0.0, 120.0, 240.0])
# Initial uncertainty: 100 m per position axis, 0.1 m/s per velocity axis.
P0: Vec = np.diag([100.0**2] * 3 + [0.1**2] * 3)
RUNS = 30
SEED = 20240607
LOW_Q, HIGH_Q = 0.0005, 0.9995

SOLVER = DormandPrince853(rtol=1e-12, atol=[1e-6] * 3 + [1e-9] * 3)


def _truth_initial_state() -> Vec:
    a, e, inc = 7.0e6, 0.01, np.radians(51.6)
    rp = a * (1.0 - e)
    vp = float(np.sqrt(MU * (1.0 + e) / rp))
    return np.array([rp, 0.0, 0.0, 0.0, vp * np.cos(inc), vp * np.sin(inc)])


def two_body(t: float, y: Any) -> Any:
    return lk.concat([y[3:], -MU * y[:3] / lk.norm(y[:3]) ** 3])


def station(k: int, t: float) -> Vec:
    theta = STATION_LON[k] + EARTH_RATE * t
    c = np.cos(STATION_LAT[k])
    return EARTH_RADIUS * np.array([c * np.cos(theta), c * np.sin(theta), np.sin(STATION_LAT[k])])


def ranges(state: Any, t: float) -> Any:
    """Ranges from the three stations to ``state`` at time ``t``, shape ``(3,)``."""
    return lk.concat([lk.norm(state[:3] - station(k, t)).reshape(1) for k in range(3)])


def propagate(t0: float, x: Any, t1: float) -> Any:
    return SOLVER.solve(two_body, (t0, t1), x).y


@dataclass(frozen=True)
class Scenario:
    x0_true: Vec
    x_end_true: Vec
    x0_guess: Vec
    z: Vec  # shape (epochs, 3)


def _scenario(rng: np.random.Generator) -> Scenario:
    x0_true = _truth_initial_state()
    sol = SOLVER.solve(two_body, (0.0, float(TIMES[-1])), x0_true, dense=True).sol
    assert sol is not None
    truth = np.array([np.asarray(ranges(np.asarray(sol(t)), t)) for t in TIMES])
    z = truth + SIGMA_RANGE * rng.standard_normal(truth.shape)
    guess = x0_true + rng.multivariate_normal(np.zeros(6), P0)
    return Scenario(x0_true, np.asarray(sol(TIMES[-1])), guess, z)


def _batch(scn: Scenario, prior: fit.Prior | None = None) -> fit.FitResult:
    observed = scn.z.ravel()

    def residual(x: Any) -> Any:
        sol = SOLVER.solve(two_body, (0.0, float(TIMES[-1])), x, dense=True).sol
        assert sol is not None
        return observed - lk.concat([ranges(sol(t), t) for t in TIMES])

    weights = np.full(observed.size, 1.0 / SIGMA_RANGE**2)
    return fit.least_squares(residual, scn.x0_guess, weights=weights, prior=prior)


def _ekf(scn: Scenario) -> tuple[GaussianState, float]:
    """Run the EKF over all epochs; return the final state and the summed NIS."""
    ekf = ExtendedKalmanFilter(propagate, np.zeros((6, 6)))
    state = GaussianState(0.0, scn.x0_guess, P0)
    noise = np.eye(3) * SIGMA_RANGE**2
    nis = 0.0
    for t, z in zip(TIMES, scn.z, strict=True):
        state = ekf.predict(state, float(t))

        def model(x: Any, t: float = float(t)) -> Any:
            return ranges(x, t)

        result = ekf.update(state, Measurement(float(t), z, noise, model))
        assert result.accepted
        state = result.state
        nis += result.nis
    return state, nis


def _nees(error: Vec, covariance: Vec) -> float:
    return float(error @ np.linalg.solve(covariance, error))


def _assert_chi2(value: float, df: int, label: str) -> None:
    dist = stats.chi_squared(float(df))
    lo, hi = (float(v) for v in dist.ppf([LOW_Q, HIGH_Q]))
    assert lo <= value <= hi, f"{label}: {value:.2f} not in [{lo:.2f}, {hi:.2f}] (df={df})"


@pytest.mark.req("7.1", "7.2", "8.5", "8.6")
def test_single_pass_recovers_orbit_by_batch_and_ekf() -> None:
    scn = _scenario(np.random.default_rng(SEED))
    batch = _batch(scn)
    assert batch.reason
    assert batch.rank == 6
    assert batch.rms == pytest.approx(SIGMA_RANGE, rel=0.2)
    # Recovered to metres from a 100 m start.
    assert np.max(np.abs(batch.x[:3] - scn.x0_true[:3])) < 30.0
    assert np.max(np.abs(batch.x[3:] - scn.x0_true[3:])) < 0.05

    final, _ = _ekf(scn)
    assert np.max(np.abs(final.mean[:3] - scn.x_end_true[:3])) < 30.0
    np.testing.assert_allclose(final.covariance, final.covariance.T, rtol=0, atol=0)


@pytest.mark.req("7.1", "8.3", "8.5")
def test_batch_with_prior_and_ekf_agree() -> None:
    """With the EKF's initial covariance as prior, the batch fit propagated to the last
    epoch equals the EKF estimate (both solve the same linearized problem)."""
    scn = _scenario(np.random.default_rng(SEED + 1))
    batch = _batch(scn, fit.Prior(scn.x0_guess, P0))
    end = propagate(0.0, variables(batch.x), float(TIMES[-1]))
    phi = np.asarray(end.jacobian)
    mean = np.asarray(end.value)
    cov = phi @ batch.covariance @ phi.T
    final, _ = _ekf(scn)
    sigma = np.sqrt(np.diag(cov))
    assert np.max(np.abs(mean - final.mean) / sigma) < 1e-3
    assert np.max(np.abs(cov - final.covariance) / np.outer(sigma, sigma)) < 1e-4


@pytest.mark.req("7.1", "8.6")
def test_errors_are_consistent_with_reported_covariances() -> None:
    rng = np.random.default_rng(SEED + 2)
    m = TIMES.size * 3
    batch_nees = ekf_nees = ekf_nis = batch_chi2 = 0.0
    normalized: list[Vec] = []
    for _ in range(RUNS):
        scn = _scenario(rng)
        batch = _batch(scn)
        err = batch.x - scn.x0_true
        batch_nees += _nees(err, batch.covariance)
        normalized.append(err / np.sqrt(np.diag(batch.covariance)))
        batch_chi2 += float(np.sum(batch.residuals**2)) / SIGMA_RANGE**2
        final, nis = _ekf(scn)
        ekf_nees += _nees(final.mean - scn.x_end_true, final.covariance)
        ekf_nis += nis

    _assert_chi2(batch_nees, 6 * RUNS, "batch NEES")
    _assert_chi2(ekf_nees, 6 * RUNS, "EKF NEES")
    _assert_chi2(ekf_nis, m * RUNS, "EKF NIS")
    _assert_chi2(batch_chi2, (m - 6) * RUNS, "batch residual chi-squared")
    # Per component, the normalized errors have mean 0 and variance 1.
    e = np.array(normalized)
    assert np.all(np.abs(e.mean(axis=0)) < 5.0 / np.sqrt(RUNS))
    for k in range(6):
        _assert_chi2(float(np.sum(e[:, k] ** 2)), RUNS, f"normalized error component {k}")
