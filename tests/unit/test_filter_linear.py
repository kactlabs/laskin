"""Unit tests for the linear Kalman filter (task 13.1)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy import stats

from laskin.errors import DimensionError
from laskin.filter import GaussianState, LinearKalmanFilter, Measurement, UpdateResult

F = np.array([[1.0, 1.0], [0.0, 1.0]])
Q = np.diag([0.01, 0.02])
H = np.array([[1.0, 0.0]])
R = np.array([[0.5]])


def _state() -> GaussianState:
    return GaussianState(
        t=0.0, mean=np.array([1.0, 2.0]), covariance=np.array([[2.0, 0.3], [0.3, 1.0]])
    )


def test_dataclasses_frozen_with_slots() -> None:
    s = _state()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.t = 1.0  # type: ignore[misc]
    assert not hasattr(s, "__dict__")
    m = Measurement(t=1.0, value=np.array([1.0]), noise=R, model=H)
    assert not hasattr(m, "__dict__")
    assert UpdateResult.__slots__


def test_predict_linear() -> None:
    kf = LinearKalmanFilter(F, Q)
    p = kf.predict(_state(), 1.0)
    assert p.t == 1.0
    np.testing.assert_allclose(p.mean, F @ [1.0, 2.0])
    np.testing.assert_allclose(p.covariance, F @ _state().covariance @ F.T + Q)


@pytest.mark.req("8.2")
def test_update_matches_standard_gain_form() -> None:
    kf = LinearKalmanFilter(F, Q)
    s = _state()
    z = np.array([1.4])
    res = kf.update(s, Measurement(t=0.0, value=z, noise=R, model=H))
    s_cov = H @ s.covariance @ H.T + R
    gain = s.covariance @ H.T @ np.linalg.inv(s_cov)
    np.testing.assert_allclose(res.state.mean, s.mean + gain @ (z - H @ s.mean), rtol=1e-12)
    np.testing.assert_allclose(
        res.state.covariance, (np.eye(2) - gain @ H) @ s.covariance, rtol=1e-10
    )


@pytest.mark.req("8.2")
def test_joseph_form_keeps_positive_definite_with_suboptimal_structure() -> None:
    # Near-singular prior and tiny noise: the short form loses definiteness more easily.
    s = GaussianState(0.0, np.zeros(2), np.array([[1.0, 1.0 - 1e-12], [1.0 - 1e-12, 1.0]]))
    kf = LinearKalmanFilter(F, Q)
    res = kf.update(s, Measurement(0.0, np.array([0.1]), np.array([[1e-14]]), H))
    assert np.linalg.eigvalsh(res.state.covariance).min() >= -1e-12


@pytest.mark.req("8.3")
def test_covariances_symmetric_after_every_step() -> None:
    kf = LinearKalmanFilter(F, Q)
    s = GaussianState(0.0, np.array([1.0, 2.0]), np.array([[2.0, 0.3 + 1e-9], [0.3, 1.0]]))
    for k in range(1, 6):
        s = kf.predict(s, float(k))
        np.testing.assert_array_equal(s.covariance, s.covariance.T)
        s = kf.update(s, Measurement(float(k), np.array([k * 1.0]), R, H)).state
        np.testing.assert_array_equal(s.covariance, s.covariance.T)


@pytest.mark.req("8.6")
def test_innovation_outputs() -> None:
    kf = LinearKalmanFilter(F, Q)
    s = _state()
    z = np.array([2.0])
    res = kf.update(s, Measurement(0.0, z, R, H))
    s_cov = H @ s.covariance @ H.T + R
    y = z - H @ s.mean
    np.testing.assert_allclose(res.innovation, y)
    np.testing.assert_allclose(res.innovation_covariance, s_cov)
    assert res.nis == pytest.approx(float(y @ np.linalg.solve(s_cov, y)))
    assert res.accepted is True


@pytest.mark.req("8.4")
def test_gate_rejects_and_records() -> None:
    kf = LinearKalmanFilter(F, Q, gate=0.99)
    s = _state()
    res = kf.update(s, Measurement(0.0, np.array([100.0]), R, H))
    assert res.accepted is False
    np.testing.assert_array_equal(res.state.mean, s.mean)
    np.testing.assert_array_equal(res.state.covariance, s.covariance)
    assert res.nis > stats.chi2.ppf(0.99, 1)


@pytest.mark.req("8.4")
def test_gate_accepts_inside_limit() -> None:
    kf = LinearKalmanFilter(F, Q, gate=0.99)
    res = kf.update(_state(), Measurement(0.0, np.array([1.2]), R, H))
    assert res.accepted is True
    assert not np.array_equal(res.state.mean, _state().mean)


@pytest.mark.req("8.4")
def test_gate_uses_measurement_size() -> None:
    h2 = np.eye(2)
    r2 = np.eye(2) * 0.5
    s = _state()
    # NIS between chi2 limit for 1 dof and for 2 dof at 0.95 must be accepted with 2 measurements.
    s_cov = h2 @ s.covariance @ h2.T + r2
    chol = np.linalg.cholesky(s_cov)
    y = chol @ np.array([2.0, 0.0])  # NIS = 4 (> 3.84, < 5.99)
    kf = LinearKalmanFilter(F, Q, gate=0.95)
    res = kf.update(s, Measurement(0.0, h2 @ s.mean + y, r2, h2))
    assert res.nis == pytest.approx(4.0)
    assert res.accepted is True


@pytest.mark.parametrize("gate", [0.0, 1.0, -0.1, 1.5])
def test_invalid_gate(gate: float) -> None:
    with pytest.raises(ValueError):
        LinearKalmanFilter(F, Q, gate=gate)


def test_dimension_errors() -> None:
    with pytest.raises(DimensionError):
        LinearKalmanFilter(np.ones((2, 3)), Q)
    with pytest.raises(DimensionError):
        LinearKalmanFilter(F, np.eye(3))
    kf = LinearKalmanFilter(F, Q)
    bad = GaussianState(0.0, np.zeros(3), np.eye(3))
    with pytest.raises(DimensionError):
        kf.predict(bad, 1.0)
    with pytest.raises(DimensionError):
        kf.update(_state(), Measurement(0.0, np.array([1.0]), R, np.ones((1, 3))))
    with pytest.raises(DimensionError):
        kf.update(_state(), Measurement(0.0, np.array([1.0, 2.0]), R, H))
    with pytest.raises(DimensionError):
        kf.update(_state(), Measurement(0.0, np.array([1.0]), np.eye(2), H))
    with pytest.raises(DimensionError):
        GaussianState(0.0, np.zeros(2), np.eye(3))


def test_callable_transition_and_noise() -> None:
    kf = LinearKalmanFilter(
        lambda t0, t1: np.array([[1.0, t1 - t0], [0.0, 1.0]]),
        lambda t0, t1: Q * (t1 - t0),
    )
    p = kf.predict(_state(), 2.0)
    np.testing.assert_allclose(p.mean, [5.0, 2.0])
    np.testing.assert_allclose(p.covariance[1, 1], 1.0 + 0.04)
