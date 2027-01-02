"""Property 8: Filters agree on linear problems.

**Property 8: Filters agree on linear problems.**
**Validates: Requirements 8.1, 8.3**

For random linear Gaussian problems, the linear, extended and unscented Kalman filters
produce the same means and covariances after several predict/update steps, and every
covariance is symmetric.

Generators and tolerances
-------------------------
Matrix entries are multiples of 1e-3 in ``[-1, 1]`` (no denormal-scale values, for which a
relative difference is meaningless). ``F`` is scaled to spectral norm at most 1.2.
``Q``, ``R`` and the initial covariance are ``A A^T + 0.1 I`` with ``A`` entries in ``[-1, 1]``
(symmetric, with eigenvalues at least 0.1, so well-conditioned).
``H`` has entries in ``[-1, 1]``. Means and covariances are compared
with relative difference ``max|a - b| / max|b|`` below 1e-9.
Symmetry is checked exactly for the covariance of every filter.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from laskin.filter import (
    ExtendedKalmanFilter,
    GaussianState,
    LinearKalmanFilter,
    Measurement,
    UnscentedKalmanFilter,
)

Vec = NDArray[np.float64]

_SETTINGS = settings(max_examples=150, deadline=None)
_RTOL = 1e-9
_entry = st.integers(min_value=-1000, max_value=1000).map(lambda k: k / 1000.0)


def _rel(a: Vec, b: Vec) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def _spd(a: Vec) -> Vec:
    out: Vec = a @ a.T + 0.1 * np.eye(a.shape[0])
    return out


@st.composite
def _problems(draw: st.DrawFn) -> tuple[Vec, Vec, Vec, Vec, Vec, Vec, list[Vec]]:
    n = draw(st.integers(min_value=1, max_value=4))
    m = draw(st.integers(min_value=1, max_value=n))
    steps = draw(st.integers(min_value=2, max_value=5))

    def mat(r: int, c: int) -> Vec:
        vals = draw(st.lists(_entry, min_size=r * c, max_size=r * c))
        return np.asarray(vals, dtype=float).reshape(r, c)

    f = mat(n, n)
    norm = float(np.linalg.norm(f, 2))
    if norm > 1.2:
        f = f * (1.2 / norm)
    q, p0, r = _spd(mat(n, n)), _spd(mat(n, n)), _spd(mat(m, m))
    h = mat(m, n)
    x0 = mat(n, 1).ravel()
    zs = [mat(m, 1).ravel() * 5.0 for _ in range(steps)]
    return f, q, h, r, x0, p0, zs


# Feature: laskin, Property 8
@pytest.mark.req("8.1")
@pytest.mark.req("8.3")
@_SETTINGS
@given(problem=_problems())
def test_property_8_filters_agree_on_linear_problems(
    problem: tuple[Vec, Vec, Vec, Vec, Vec, Vec, list[Vec]],
) -> None:
    """Property 8: Filters agree on linear problems."""
    f, q, h, r, x0, p0, zs = problem

    def transition(t0: float, x: Vec, t1: float) -> Vec:
        out: Vec = f @ x
        return out

    def model(x: Vec) -> Vec:
        out: Vec = h @ x
        return out

    kf = LinearKalmanFilter(f, q)
    ekf = ExtendedKalmanFilter(transition, q)
    ukf = UnscentedKalmanFilter(transition, q)
    sk = se = su = GaussianState(t=0.0, mean=x0, covariance=p0)
    for i, z in enumerate(zs, start=1):
        t = float(i)
        sk, se, su = kf.predict(sk, t), ekf.predict(se, t), ukf.predict(su, t)
        sk = kf.update(sk, Measurement(t, z, r, h)).state
        se = ekf.update(se, Measurement(t, z, r, model)).state
        su = ukf.update(su, Measurement(t, z, r, model)).state
        for s in (sk, se, su):
            assert np.array_equal(s.covariance, s.covariance.T)
        for other in (se, su):
            assert _rel(other.mean, sk.mean) < _RTOL
            assert _rel(other.covariance, sk.covariance) < _RTOL
