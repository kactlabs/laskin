"""Unit tests for the unscented Kalman filter (task 13.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.errors import DimensionError, SingularMatrixError
from laskin.filter import (
    ExtendedKalmanFilter,
    GaussianState,
    LinearKalmanFilter,
    Measurement,
    UnscentedKalmanFilter,
)

Vec = NDArray[np.float64]

F = np.array([[1.0, 1.0], [0.0, 1.0]])
Q = np.diag([0.01, 0.02])
H = np.array([[1.0, 0.0]])
R = np.array([[0.5]])


def _state() -> GaussianState:
    return GaussianState(
        t=0.0, mean=np.array([1.0, 2.0]), covariance=np.array([[2.0, 0.3], [0.3, 1.0]])
    )


def linear_transition(t0: float, x: Vec, t1: float) -> Vec:
    out: Vec = F @ x
    return out


def range_model(x: Any) -> Any:
    return lk.concat([lk.sqrt(x[0:1] ** 2 + x[1:2] ** 2)])


def _rel(a: Vec, b: Vec) -> float:
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.req("8.1")
def test_agrees_with_kf_and_ekf_on_linear_problem() -> None:
    kf = LinearKalmanFilter(F, Q)
    ekf = ExtendedKalmanFilter(linear_transition, Q)
    ukf = UnscentedKalmanFilter(linear_transition, Q)
    sk = se = su = _state()
    zs = [2.5, 4.1, 5.2, 7.9]
    for i, z in enumerate(zs, start=1):
        sk, se, su = kf.predict(sk, float(i)), ekf.predict(se, float(i)), ukf.predict(su, float(i))
        rk = kf.update(sk, Measurement(float(i), np.array([z]), R, H))
        re = ekf.update(se, Measurement(float(i), np.array([z]), R, lambda x: H @ x))
        ru = ukf.update(su, Measurement(float(i), np.array([z]), R, lambda x: H @ x))
        sk, se, su = rk.state, re.state, ru.state
        for other in (sk, se):
            assert _rel(su.mean, other.mean) < 1e-9
            assert _rel(su.covariance, other.covariance) < 1e-9
        assert _rel(ru.innovation, rk.innovation) < 1e-9
        assert _rel(ru.innovation_covariance, rk.innovation_covariance) < 1e-9
        assert abs(ru.nis - rk.nis) / rk.nis < 1e-9


@pytest.mark.req("8.1")
def test_constant_h_matrix_model_matches_callable_model() -> None:
    s = _state()
    z = np.array([2.5])
    ukf = UnscentedKalmanFilter(linear_transition, Q)
    a = ukf.update(s, Measurement(0.0, z, R, H))
    b = ukf.update(s, Measurement(0.0, z, R, lambda x: H @ x))
    np.testing.assert_allclose(a.state.mean, b.state.mean, rtol=1e-12)
    np.testing.assert_allclose(a.state.covariance, b.state.covariance, rtol=1e-12)


@pytest.mark.req("8.1")
def test_quadratic_measurement_mean_is_exact() -> None:
    # For y = x^2 with x ~ N(m, p), E[y] = m^2 + p and the unscented transform is exact.
    m, p, r = 1.5, 0.4, 0.1
    s = GaussianState(0.0, np.array([m]), np.array([[p]]))
    z = np.array([3.0])
    res = UnscentedKalmanFilter(lambda t0, x, t1: x, np.zeros((1, 1))).update(
        s, Measurement(0.0, z, np.array([[r]]), lambda x: x**2)
    )
    np.testing.assert_allclose(res.innovation, z - (m * m + p), rtol=1e-12)
    # The innovation variance is at least the linearized value plus noise.
    assert res.innovation_covariance[0, 0] >= 4 * m * m * p + r - 1e-12


@pytest.mark.req("8.1")
def test_nonlinear_update_close_to_ekf_for_small_covariance() -> None:
    s = GaussianState(0.0, np.array([3.0, 4.0]), np.diag([1e-6, 1e-6]))
    z = Measurement(0.0, np.array([5.3]), R, range_model)
    u = UnscentedKalmanFilter(linear_transition, Q).update(s, z)
    e = ExtendedKalmanFilter(linear_transition, Q).update(s, z)
    np.testing.assert_allclose(u.state.mean, e.state.mean, rtol=1e-6)
    np.testing.assert_allclose(u.innovation, e.innovation, rtol=1e-6)


@pytest.mark.req("8.3")
def test_covariances_stay_symmetric() -> None:
    ukf = UnscentedKalmanFilter(linear_transition, Q)
    s = ukf.predict(_state(), 1.0)
    assert np.array_equal(s.covariance, s.covariance.T)
    res = ukf.update(s, Measurement(1.0, np.array([5.0]), R, range_model))
    assert np.array_equal(res.state.covariance, res.state.covariance.T)
    assert np.array_equal(res.innovation_covariance, res.innovation_covariance.T)


@pytest.mark.req("8.3")
def test_returns_innovation_covariance_and_nis() -> None:
    s = _state()
    res = UnscentedKalmanFilter(linear_transition, Q).update(
        s, Measurement(0.0, np.array([2.5]), R, H)
    )
    np.testing.assert_allclose(res.innovation, [1.5])
    expected_s = H @ s.covariance @ H.T + R
    np.testing.assert_allclose(res.innovation_covariance, expected_s, rtol=1e-12)
    np.testing.assert_allclose(res.nis, 1.5**2 / expected_s[0, 0], rtol=1e-12)
    assert res.accepted


@pytest.mark.req("8.3")
def test_gate_rejects_outlier_and_accepts_inlier() -> None:
    s = GaussianState(0.0, np.array([3.0, 4.0]), np.eye(2))
    ukf = UnscentedKalmanFilter(linear_transition, Q, gate=0.99)
    bad = ukf.update(s, Measurement(0.0, np.array([50.0]), R, range_model))
    assert not bad.accepted and bad.state is s and bad.nis > 6.63
    assert ukf.update(s, Measurement(0.0, np.array([5.2]), R, range_model)).accepted
    with pytest.raises(ValueError):
        UnscentedKalmanFilter(linear_transition, Q, gate=1.5)


@pytest.mark.req("8.3")
def test_non_psd_covariance_raises_singular_matrix_error() -> None:
    bad = GaussianState(0.0, np.array([1.0, 2.0]), np.array([[1.0, 2.0], [2.0, 1.0]]))
    ukf = UnscentedKalmanFilter(linear_transition, Q)
    with pytest.raises(SingularMatrixError):
        ukf.predict(bad, 1.0)
    with pytest.raises(SingularMatrixError):
        ukf.update(bad, Measurement(0.0, np.array([1.0]), R, H))
    nan = GaussianState(0.0, np.array([1.0, 2.0]), np.full((2, 2), np.nan))
    with pytest.raises(SingularMatrixError):
        ukf.predict(nan, 1.0)


@pytest.mark.req("8.3")
def test_singular_psd_covariance_is_accepted() -> None:
    s = GaussianState(0.0, np.array([1.0, 2.0]), np.array([[1.0, 0.0], [0.0, 0.0]]))
    pred = UnscentedKalmanFilter(linear_transition, Q).predict(s, 1.0)
    np.testing.assert_allclose(pred.covariance, F @ s.covariance @ F.T + Q, atol=1e-12)


@pytest.mark.req("8.1")
def test_callable_process_noise_parameters_and_dimension_errors() -> None:
    ukf = UnscentedKalmanFilter(linear_transition, lambda t0, t1: Q * (t1 - t0))
    p = ukf.predict(_state(), 2.0)
    np.testing.assert_allclose(p.covariance, F @ _state().covariance @ F.T + 2 * Q, rtol=1e-12)
    with pytest.raises(DimensionError):
        UnscentedKalmanFilter(linear_transition, np.eye(3)).predict(_state(), 1.0)
    with pytest.raises(DimensionError):
        ukf.update(_state(), Measurement(0.0, np.array([1.0, 2.0]), np.eye(2), range_model))
    with pytest.raises(DimensionError):
        ukf.update(_state(), Measurement(0.0, np.array([1.0]), R, np.ones((1, 3))))
    with pytest.raises(DimensionError):
        UnscentedKalmanFilter(lambda t0, x, t1: x[:1], Q).predict(_state(), 1.0)
    with pytest.raises(ValueError):
        UnscentedKalmanFilter(linear_transition, Q, alpha=0.0)
    with pytest.raises(ValueError):
        UnscentedKalmanFilter(linear_transition, Q, kappa=-5.0).predict(_state(), 1.0)


@pytest.mark.req("8.1")
@pytest.mark.parametrize(
    ("alpha", "beta", "kappa"), [(1.0, 2.0, 0.0), (0.5, 2.0, 1.0), (1e-1, 0.0, 3.0)]
)
def test_parameters_keep_linear_agreement(alpha: float, beta: float, kappa: float) -> None:
    kf = LinearKalmanFilter(F, Q)
    ukf = UnscentedKalmanFilter(linear_transition, Q, alpha=alpha, beta=beta, kappa=kappa)
    a = kf.predict(_state(), 1.0)
    b: Any = ukf.predict(_state(), 1.0)
    np.testing.assert_allclose(b.mean, a.mean, rtol=1e-9)
    np.testing.assert_allclose(b.covariance, a.covariance, rtol=1e-8)
