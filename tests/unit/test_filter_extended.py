"""Unit tests for the extended Kalman filter (task 13.2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import jacobian
from laskin.errors import DimensionError
from laskin.filter import (
    ExtendedKalmanFilter,
    GaussianState,
    LinearKalmanFilter,
    Measurement,
)
from laskin.ode import DormandPrince853

Vec = NDArray[np.float64]

F = np.array([[1.0, 1.0], [0.0, 1.0]])
Q = np.diag([0.01, 0.02])
H = np.array([[1.0, 0.0]])
R = np.array([[0.5]])


def _state() -> GaussianState:
    return GaussianState(
        t=0.0, mean=np.array([1.0, 2.0]), covariance=np.array([[2.0, 0.3], [0.3, 1.0]])
    )


def pendulum(t: float, s: Any) -> Any:
    """Nonlinear oscillator ``theta'' = -sin(theta) - 0.1 omega``."""
    return lk.concat([s[1:2], -lk.sin(s[0:1]) - 0.1 * s[1:2]])


def propagate(t0: float, x: Any, t1: float) -> Any:
    solver = DormandPrince853(rtol=1e-12, atol=1e-13)
    return solver.solve(pendulum, (t0, t1), x).y


def range_model(x: Any) -> Any:
    return lk.concat([lk.sqrt(x[0:1] ** 2 + x[1:2] ** 2)])


def linear_transition(t0: float, x: Any, t1: float) -> Any:
    return F @ x


@pytest.mark.req("8.5")
def test_predict_jacobian_through_ode_matches_finite_differences() -> None:
    x0 = np.array([1.0, 0.3])
    p0 = np.array([[0.2, 0.05], [0.05, 0.1]])
    ekf = ExtendedKalmanFilter(propagate, Q)
    pred = ekf.predict(GaussianState(0.0, x0, p0), 2.0)
    eps = 1e-6
    jac = np.empty((2, 2))
    for k in range(2):
        d = np.zeros(2)
        d[k] = eps
        jac[:, k] = (propagate(0.0, x0 + d, 2.0) - propagate(0.0, x0 - d, 2.0)) / (2 * eps)
    np.testing.assert_allclose(pred.mean, propagate(0.0, x0, 2.0), rtol=1e-12)
    np.testing.assert_allclose(pred.covariance, jac @ p0 @ jac.T + Q, rtol=1e-6, atol=1e-9)


@pytest.mark.req("8.5")
def test_measurement_jacobian_is_automatic() -> None:
    x = np.array([3.0, 4.0])
    s = GaussianState(0.0, x, np.eye(2))
    z = np.array([5.5])
    res = ExtendedKalmanFilter(linear_transition, Q).update(s, Measurement(0.0, z, R, range_model))
    h = np.array([[0.6, 0.8]])
    np.testing.assert_allclose(res.innovation, [0.5])
    np.testing.assert_allclose(res.innovation_covariance, h @ h.T + R)


@pytest.mark.req("8.5")
def test_explicit_jacobians_are_used_and_match_automatic() -> None:
    x0 = np.array([1.0, 0.3])
    s = GaussianState(0.0, x0, 0.1 * np.eye(2))

    def f_jac(t0: float, x: Vec, t1: float) -> Vec:
        return np.asarray(jacobian(lambda v: propagate(t0, v, t1), x))

    auto = ExtendedKalmanFilter(propagate, Q).predict(s, 1.0)
    given = ExtendedKalmanFilter(propagate, Q, transition_jacobian=f_jac)
    # plain arrays reach the transition when a Jacobian is given
    plain = ExtendedKalmanFilter(
        lambda t0, x, t1: np.asarray(propagate(t0, x, t1)), Q, transition_jacobian=f_jac
    ).predict(s, 1.0)
    np.testing.assert_allclose(plain.covariance, auto.covariance, rtol=1e-10)
    assert given.gate is None

    z = Measurement(1.0, np.array([1.2]), R, range_model, jacobian=lambda x: np.array([[1.0, 0.0]]))
    res = ExtendedKalmanFilter(propagate, Q).update(auto, z)
    np.testing.assert_allclose(res.innovation_covariance, H @ auto.covariance @ H.T + R, rtol=1e-12)


@pytest.mark.req("8.2")
def test_update_uses_joseph_form() -> None:
    s = _state()
    z = Measurement(0.0, np.array([1.4]), R, range_model)
    res = ExtendedKalmanFilter(linear_transition, Q).update(s, z)
    x = s.mean
    h = np.array([[x[0], x[1]]]) / np.hypot(*x)
    k = s.covariance @ h.T @ np.linalg.inv(h @ s.covariance @ h.T + R)
    ikh = np.eye(2) - k @ h
    np.testing.assert_allclose(
        res.state.covariance, ikh @ s.covariance @ ikh.T + k @ R @ k.T, rtol=1e-12
    )


@pytest.mark.req("8.2")
def test_linear_problem_agrees_with_linear_filter() -> None:
    s = _state()
    kf = LinearKalmanFilter(F, Q)
    ekf = ExtendedKalmanFilter(linear_transition, Q)
    zk = Measurement(1.0, np.array([2.5]), R, H)
    ze = Measurement(1.0, np.array([2.5]), R, lambda x: H @ x)
    a = kf.update(kf.predict(s, 1.0), zk)
    b = ekf.update(ekf.predict(s, 1.0), ze)
    np.testing.assert_allclose(b.state.mean, a.state.mean, rtol=1e-12)
    np.testing.assert_allclose(b.state.covariance, a.state.covariance, rtol=1e-12)
    np.testing.assert_allclose(b.nis, a.nis, rtol=1e-12)


@pytest.mark.req("8.3")
def test_covariances_stay_symmetric() -> None:
    x0 = np.array([1.0, 0.3])
    s = GaussianState(0.0, x0, np.array([[0.2, 0.05], [0.05, 0.1]]))
    ekf = ExtendedKalmanFilter(propagate, Q)
    for i in range(1, 4):
        s = ekf.predict(s, float(i))
        assert np.array_equal(s.covariance, s.covariance.T)
        s = ekf.update(s, Measurement(float(i), np.array([1.0]), R, range_model)).state
        assert np.array_equal(s.covariance, s.covariance.T)


def test_gate_rejects_outlier_and_accepts_inlier() -> None:
    s = GaussianState(0.0, np.array([3.0, 4.0]), np.eye(2))
    ekf = ExtendedKalmanFilter(linear_transition, Q, gate=0.99)
    bad = ekf.update(s, Measurement(0.0, np.array([50.0]), R, range_model))
    assert not bad.accepted and bad.state is s and bad.nis > 6.63
    good = ekf.update(s, Measurement(0.0, np.array([5.2]), R, range_model))
    assert good.accepted
    with pytest.raises(ValueError):
        ExtendedKalmanFilter(linear_transition, Q, gate=1.5)


def test_callable_process_noise_and_dimension_errors() -> None:
    ekf = ExtendedKalmanFilter(linear_transition, lambda t0, t1: Q * (t1 - t0))
    p = ekf.predict(_state(), 2.0)
    np.testing.assert_allclose(p.covariance, F @ _state().covariance @ F.T + 2 * Q)
    with pytest.raises(DimensionError):
        ExtendedKalmanFilter(linear_transition, np.eye(3)).predict(_state(), 1.0)
    with pytest.raises(DimensionError):
        ekf.update(_state(), Measurement(0.0, np.array([1.0, 2.0]), np.eye(2), range_model))
