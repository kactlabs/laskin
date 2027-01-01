"""Kepler orbit accuracy of DP8(5,3) dense output against the analytic solution (task 7.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.ode import DormandPrince853

Vec = NDArray[np.float64]

MU = 3.986004418e14
SEMI_MAJOR = 7.0e6
ORBITS = 10
SAMPLES = 20_001


def kepler_rhs(t: float, y: Vec) -> Vec:
    r = y[:3]
    return np.concatenate([y[3:], -MU * r / float(np.linalg.norm(r)) ** 3])


def solve_kepler_equation(mean: Vec, e: float) -> Vec:
    """Eccentric anomaly from ``E - e sin E = M`` by Newton's method, to rounding."""
    big_e = mean + e * np.sin(mean)
    for _ in range(100):
        step = (big_e - e * np.sin(big_e) - mean) / (1.0 - e * np.cos(big_e))
        big_e = big_e - step
        if float(np.max(np.abs(step))) < 1e-15:
            break
    return big_e


def analytic(t: Vec, e: float) -> Vec:
    """Analytic state ``(k, 6)`` of the orbit that starts at perigee in the x-y plane."""
    n = math.sqrt(MU / SEMI_MAJOR**3)
    big_e = solve_kepler_equation(n * t, e)
    root = math.sqrt(1.0 - e * e)
    cos_e, sin_e = np.cos(big_e), np.sin(big_e)
    rate = SEMI_MAJOR * n / (1.0 - e * cos_e)
    zero = np.zeros_like(t)
    return np.stack(
        [
            SEMI_MAJOR * (cos_e - e),
            SEMI_MAJOR * root * sin_e,
            zero,
            -rate * sin_e,
            rate * root * cos_e,
            zero,
        ],
        axis=1,
    )


def _max_errors(e: float) -> tuple[float, float]:
    period = 2.0 * math.pi * math.sqrt(SEMI_MAJOR**3 / MU)
    t_end = ORBITS * period
    y0 = analytic(np.array([0.0]), e)[0]
    atol = np.array([1e-6] * 3 + [1e-9] * 3)
    res = DormandPrince853(rtol=1e-12, atol=atol).solve(kepler_rhs, (0.0, t_end), y0, dense=True)
    assert res.sol is not None
    times = np.linspace(0.0, t_end, SAMPLES)
    got = np.asarray(res.sol(times))
    err = got - analytic(times, e)
    return (
        float(np.max(np.linalg.norm(err[:, :3], axis=1))),
        float(np.max(np.linalg.norm(err[:, 3:], axis=1))),
    )


def test_analytic_solution_is_consistent() -> None:
    """The truth satisfies the radius and energy relations of the orbit."""
    e = 0.7
    times = np.linspace(0.0, 1e4, 50)
    state = analytic(times, e)
    r = np.linalg.norm(state[:, :3], axis=1)
    v2 = np.sum(state[:, 3:] ** 2, axis=1)
    assert np.allclose(v2, MU * (2.0 / r - 1.0 / SEMI_MAJOR), rtol=1e-12)
    assert np.all(r >= SEMI_MAJOR * (1 - e) * (1 - 1e-12))
    assert np.all(r <= SEMI_MAJOR * (1 + e) * (1 + 1e-12))


@pytest.mark.req("18.1")
def test_kepler_e01_dense_position_error() -> None:
    pos, _ = _max_errors(0.1)
    assert pos < 0.01


@pytest.mark.req("18.2")
def test_kepler_e07_dense_position_error() -> None:
    pos, _ = _max_errors(0.7)
    assert pos < 0.1
