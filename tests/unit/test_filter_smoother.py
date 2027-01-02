"""Unit tests for the Rauch-Tung-Striebel smoother (task 13.4)."""

from __future__ import annotations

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
    SmootherResult,
    rts_smooth,
    smooth,
)

Mat = NDArray[np.float64]

DT = 0.5
F = np.array([[1.0, DT], [0.0, 1.0]])
Q = np.diag([0.02, 0.05])
H = np.array([[1.0, 0.0]])
R = np.array([[0.4]])
P0 = np.array([[2.0, 0.3], [0.3, 1.0]])
X0 = np.array([0.0, 1.0])
Z = [0.7, 0.9, 2.3, 2.4, 3.8]


def _measurements() -> list[Measurement]:
    return [
        Measurement(t=DT * (k + 1), value=np.array([z]), noise=R, model=H) for k, z in enumerate(Z)
    ]


def _run_kf() -> tuple[LinearKalmanFilter, list[GaussianState]]:
    kf = LinearKalmanFilter(F, Q)
    state = GaussianState(t=0.0, mean=X0, covariance=P0)
    filtered = [state]
    for m in _measurements():
        state = kf.update(kf.predict(state, m.t), m).state
        filtered.append(state)
    return kf, filtered


def _batch_reference() -> tuple[Mat, Mat]:
    """Joint Gaussian posterior of x_0..x_N from the information form."""
    n, steps = 2, len(Z)
    size = n * (steps + 1)
    info = np.zeros((size, size))
    vec = np.zeros(size)
    p0_inv = np.linalg.inv(P0)
    info[:n, :n] += p0_inv
    vec[:n] += p0_inv @ X0
    q_inv = np.linalg.inv(Q)
    r_inv = np.linalg.inv(R)
    for k in range(steps):
        a, b = slice(n * k, n * (k + 1)), slice(n * (k + 1), n * (k + 2))
        info[a, a] += F.T @ q_inv @ F
        info[a, b] -= F.T @ q_inv
        info[b, a] -= q_inv @ F
        info[b, b] += q_inv
        info[b, b] += H.T @ r_inv @ H
        vec[b] += H.T @ r_inv @ np.array([Z[k]])
    cov: Mat = np.asarray(np.linalg.inv(info), dtype=np.float64)
    return cov @ vec, cov


@pytest.mark.req("8.3")
def test_matches_batch_reference_on_linear_problem() -> None:
    kf, filtered = _run_kf()
    result = smooth(kf, filtered)
    mean, cov = _batch_reference()
    for k, s in enumerate(result.states):
        sl = slice(2 * k, 2 * k + 2)
        np.testing.assert_allclose(s.mean, mean[sl], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(s.covariance, cov[sl, sl], rtol=1e-10, atol=1e-12)


@pytest.mark.req("8.3")
def test_last_smoothed_state_equals_last_filtered() -> None:
    kf, filtered = _run_kf()
    result = smooth(kf, filtered)
    assert result.states[-1].t == filtered[-1].t
    np.testing.assert_array_equal(result.states[-1].mean, filtered[-1].mean)
    np.testing.assert_array_equal(result.states[-1].covariance, filtered[-1].covariance)


@pytest.mark.req("8.3")
def test_smoothed_covariance_not_larger_and_symmetric() -> None:
    kf, filtered = _run_kf()
    result = smooth(kf, filtered)
    assert len(result.states) == len(filtered)
    for s, f in zip(result.states, filtered, strict=True):
        assert s.t == f.t
        np.testing.assert_array_equal(s.covariance, s.covariance.T)
        assert np.linalg.eigvalsh(f.covariance - s.covariance).min() >= -1e-12


@pytest.mark.req("8.3")
def test_extended_filter_agrees_with_linear_filter() -> None:
    kf, filtered = _run_kf()
    ekf = ExtendedKalmanFilter(lambda t0, x, t1: lk.dot(F, x), Q)
    a = smooth(kf, filtered)
    b = smooth(ekf, filtered)
    for sa, sb in zip(a.states, b.states, strict=True):
        np.testing.assert_allclose(sa.mean, sb.mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sa.covariance, sb.covariance, rtol=1e-12, atol=1e-12)


@pytest.mark.req("8.3")
def test_predict_with_jacobian_matches_predict() -> None:
    kf = LinearKalmanFilter(F, Q)
    ekf = ExtendedKalmanFilter(lambda t0, x, t1: lk.dot(F, x), Q)
    state = GaussianState(t=0.0, mean=X0, covariance=P0)
    for f in (kf, ekf):
        pred, jac = f.predict_with_jacobian(state, 1.0)
        plain = f.predict(state, 1.0)
        np.testing.assert_array_equal(pred.mean, plain.mean)
        np.testing.assert_array_equal(pred.covariance, plain.covariance)
        np.testing.assert_allclose(jac, F, atol=1e-14)


@pytest.mark.req("8.3")
def test_result_is_immutable() -> None:
    kf, filtered = _run_kf()
    result = smooth(kf, filtered)
    assert isinstance(result, SmootherResult)
    assert isinstance(result.states, tuple)
    with pytest.raises(AttributeError):
        result.states = ()  # type: ignore[misc]


@pytest.mark.req("8.3")
def test_single_state_is_returned_unchanged() -> None:
    kf, filtered = _run_kf()
    result = smooth(kf, filtered[:1])
    assert result.states == (filtered[0],)


@pytest.mark.req("8.3")
def test_singular_predicted_covariance_raises() -> None:
    zero = np.zeros((2, 2))
    filtered = [
        GaussianState(t=0.0, mean=X0, covariance=zero),
        GaussianState(t=1.0, mean=X0, covariance=zero),
    ]
    predicted = [GaussianState(t=1.0, mean=X0, covariance=zero)]
    with pytest.raises(SingularMatrixError):
        rts_smooth(filtered, predicted, [F])


@pytest.mark.req("8.3")
def test_dimension_mismatches_raise() -> None:
    _, filtered = _run_kf()
    kf = LinearKalmanFilter(F, Q)
    predicted = [kf.predict(s, s.t + DT) for s in filtered[:-1]]
    mats = [F] * len(predicted)
    with pytest.raises(DimensionError):
        rts_smooth(filtered, predicted[:-1], mats)
    with pytest.raises(DimensionError):
        rts_smooth(filtered, predicted, mats[:-1])
    with pytest.raises(DimensionError):
        rts_smooth(filtered, predicted, [np.eye(3)] * len(predicted))
    bad = [*predicted[:-1], GaussianState(t=0.0, mean=np.zeros(3), covariance=np.eye(3))]
    with pytest.raises(DimensionError):
        rts_smooth(filtered, bad, mats)
    with pytest.raises(DimensionError):
        rts_smooth([], [], [])
