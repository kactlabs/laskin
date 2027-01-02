"""Unit tests for linear least squares (task 11.1, requirements 7.1, 7.3, 7.4)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from laskin.errors import DimensionError, SingularMatrixError
from laskin.fit import FitResult, Prior, linear_least_squares


def _problem(seed: int = 0, m: int = 30, n: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(m, n))
    x_true = rng.normal(size=n)
    b = a @ x_true + 0.01 * rng.normal(size=m)
    return a, b, x_true


@pytest.mark.req("7.1")
def test_result_fields_and_frozen() -> None:
    a, b, _ = _problem()
    res = linear_least_squares(a, b)
    assert isinstance(res, FitResult)
    assert res.x.shape == (4,)
    assert res.residuals.shape == (30,)
    assert res.covariance.shape == (4, 4)
    assert res.rank == 4
    assert res.iterations == 1
    assert isinstance(res.reason, str)
    np.testing.assert_allclose(res.rms, np.sqrt(np.mean(res.residuals**2)))
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.rank = 3  # type: ignore[misc]


@pytest.mark.req("7.1")
def test_matches_numpy_lstsq_and_residual_sign() -> None:
    a, b, _ = _problem(1)
    res = linear_least_squares(a, b)
    expected = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(res.x, expected, rtol=1e-12)
    np.testing.assert_allclose(res.residuals, b - a @ res.x, atol=1e-14)
    np.testing.assert_allclose(res.covariance, np.linalg.inv(a.T @ a), rtol=1e-9)


@pytest.mark.req("7.3")
def test_ill_conditioned_problem_beats_normal_equations() -> None:
    t = np.linspace(0.0, 1.0, 40)
    a = np.vander(t, 8, increasing=True)
    x_true = np.ones(8)
    b = a @ x_true
    res = linear_least_squares(a, b)
    assert np.max(np.abs(res.x - x_true)) < 1e-5
    normal = np.linalg.solve(a.T @ a, a.T @ b)
    assert np.max(np.abs(res.x - x_true)) < np.max(np.abs(normal - x_true))


@pytest.mark.req("7.1")
def test_diagonal_weights_are_inverse_variances() -> None:
    a, b, _ = _problem(2)
    w = np.linspace(0.5, 4.0, 30)
    res = linear_least_squares(a, b, weights=w)
    sw = np.sqrt(w)
    expected = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)[0]
    np.testing.assert_allclose(res.x, expected, rtol=1e-12)
    np.testing.assert_allclose(res.covariance, np.linalg.inv(a.T @ (w[:, None] * a)), rtol=1e-9)
    np.testing.assert_allclose(res.residuals, b - a @ res.x, atol=1e-14)


@pytest.mark.req("7.1")
def test_full_inverse_covariance_weights() -> None:
    a, b, _ = _problem(3, m=12, n=3)
    rng = np.random.default_rng(9)
    g = rng.normal(size=(12, 12))
    w = g @ g.T + 12 * np.eye(12)
    res = linear_least_squares(a, b, weights=w)
    expected = np.linalg.solve(a.T @ w @ a, a.T @ w @ b)
    np.testing.assert_allclose(res.x, expected, rtol=1e-9)
    np.testing.assert_allclose(res.covariance, np.linalg.inv(a.T @ w @ a), rtol=1e-8)


@pytest.mark.req("7.1")
def test_bad_shapes_and_weights() -> None:
    a, b, _ = _problem()
    with pytest.raises(DimensionError):
        linear_least_squares(a, b[:-1])
    with pytest.raises(DimensionError):
        linear_least_squares(a, b, weights=np.ones(5))
    with pytest.raises(DimensionError):
        linear_least_squares(a, b, weights=np.ones((30, 29)))
    with pytest.raises(ValueError, match="positive"):
        linear_least_squares(a, b, weights=-np.ones(30))
    with pytest.raises(SingularMatrixError):
        linear_least_squares(a, b, weights=-np.eye(30))
    with pytest.raises(ValueError, match="finite"):
        linear_least_squares(a, np.full(30, np.nan))


@pytest.mark.req("7.4")
def test_rank_deficient_raises_with_rank() -> None:
    a, b, _ = _problem(4)
    a_def = np.column_stack([a[:, 0], a[:, 1], a[:, 0] + a[:, 1]])
    with pytest.raises(SingularMatrixError) as info:
        linear_least_squares(a_def, b)
    assert info.value.rank == 2


@pytest.mark.req("7.4")
def test_underdetermined_raises() -> None:
    with pytest.raises(SingularMatrixError) as info:
        linear_least_squares(np.ones((2, 3)), np.ones(2))
    assert info.value.rank == 1


@pytest.mark.req("7.4")
def test_rank_tol_controls_detection() -> None:
    a = np.diag([1.0, 1e-6])
    b = np.ones(2)
    with pytest.raises(SingularMatrixError) as info:
        linear_least_squares(a, b, rank_tol=1e-3)
    assert info.value.rank == 1
    assert linear_least_squares(a, b).rank == 2


@pytest.mark.req("7.4")
def test_prior_resolves_rank_deficiency() -> None:
    a = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    b = a @ np.array([1.0, 2.0])
    prior = Prior(mean=np.array([0.0, 0.0]), covariance=np.diag([4.0, 4.0]))
    res = linear_least_squares(a, b, prior=prior)
    assert res.rank == 2
    expected = np.linalg.solve(a.T @ a + np.eye(2) / 4.0, a.T @ b)
    np.testing.assert_allclose(res.x, expected, rtol=1e-9)
    assert res.residuals.shape == (3,)
    assert np.all(np.isfinite(res.covariance))


@pytest.mark.req("7.4")
def test_prior_matches_stacked_normal_equations() -> None:
    a, b, _ = _problem(5)
    rng = np.random.default_rng(1)
    h = rng.normal(size=(4, 4))
    p0 = h @ h.T + 4 * np.eye(4)
    x0 = rng.normal(size=4)
    w = np.linspace(1.0, 2.0, 30)
    res = linear_least_squares(a, b, weights=w, prior=Prior(mean=x0, covariance=p0))
    info = a.T @ (w[:, None] * a) + np.linalg.inv(p0)
    expected = np.linalg.solve(info, a.T @ (w * b) + np.linalg.inv(p0) @ x0)
    np.testing.assert_allclose(res.x, expected, rtol=1e-9)
    np.testing.assert_allclose(res.covariance, np.linalg.inv(info), rtol=1e-8)
    np.testing.assert_allclose(res.residuals, b - a @ res.x, atol=1e-14)


@pytest.mark.req("7.4")
def test_prior_shape_and_definiteness_checked() -> None:
    a, b, _ = _problem()
    with pytest.raises(DimensionError):
        linear_least_squares(a, b, prior=Prior(mean=np.zeros(3), covariance=np.eye(3)))
    with pytest.raises(DimensionError):
        linear_least_squares(a, b, prior=Prior(mean=np.zeros(4), covariance=np.eye(3)))
    with pytest.raises(SingularMatrixError):
        linear_least_squares(a, b, prior=Prior(mean=np.zeros(4), covariance=-np.eye(4)))
