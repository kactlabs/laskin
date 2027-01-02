"""Unit tests for Gauss-Newton and Levenberg-Marquardt (task 11.2, requirements 7.1, 7.2, 7.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.errors import ConvergenceError, DimensionError, SingularMatrixError
from laskin.fit import FitResult, Prior, least_squares, linear_least_squares

T = np.linspace(0.0, 2.0, 25)
TRUE = np.array([2.0, -1.3])
NOISE = 0.01 * np.random.default_rng(3).normal(size=T.size)
OBS = TRUE[0] * np.exp(TRUE[1] * T) + NOISE


def _residual(p: Any) -> Any:
    """Observed minus computed for ``y = a exp(b t)``."""
    return OBS - p[0] * lk.exp(p[1] * T)


def _jacobian(p: NDArray[np.float64]) -> NDArray[np.float64]:
    e = np.exp(p[1] * T)
    return np.column_stack([-e, -p[0] * T * e])


@pytest.mark.req("7.1")
@pytest.mark.parametrize("method", ["lm", "gauss-newton"])
def test_result_fields_and_covariance(method: str) -> None:
    res = least_squares(_residual, [1.5, -1.0], method=method)  # type: ignore[arg-type]
    assert isinstance(res, FitResult)
    np.testing.assert_allclose(res.x, TRUE, atol=0.05)
    np.testing.assert_allclose(res.residuals, _residual(res.x))
    np.testing.assert_allclose(res.rms, np.sqrt(np.mean(res.residuals**2)))
    jac = _jacobian(res.x)
    np.testing.assert_allclose(res.covariance, np.linalg.inv(jac.T @ jac), rtol=1e-8)
    assert res.rank == 2
    assert res.iterations >= 1
    assert isinstance(res.reason, str) and res.reason


@pytest.mark.req("7.2")
def test_automatic_jacobian_matches_analytic() -> None:
    auto = least_squares(_residual, [1.5, -1.0])
    manual = least_squares(_residual, [1.5, -1.0], jacobian=_jacobian)
    np.testing.assert_allclose(auto.x, manual.x, rtol=1e-9)
    np.testing.assert_allclose(auto.covariance, manual.covariance, rtol=1e-7)


@pytest.mark.req("7.1")
def test_linear_problem_matches_linear_solver() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 3))
    b = rng.normal(size=20)
    w = rng.uniform(0.5, 2.0, size=20)
    ref = linear_least_squares(a, b, weights=w)
    res = least_squares(lambda x: b - a @ x, np.zeros(3), jacobian=lambda x: -a, weights=w)
    np.testing.assert_allclose(res.x, ref.x, atol=1e-10)
    np.testing.assert_allclose(res.covariance, ref.covariance, rtol=1e-8)


@pytest.mark.req("7.1")
def test_lm_converges_from_far_start_where_gauss_newton_fails() -> None:
    start = [0.1, -6.0]
    res = least_squares(_residual, start, method="lm", max_iterations=200)
    np.testing.assert_allclose(res.x, TRUE, atol=0.05)
    with pytest.raises(ConvergenceError):
        least_squares(_residual, start, method="gauss-newton", max_iterations=30)


@pytest.mark.req("7.1")
def test_prior_pulls_solution_and_covariance() -> None:
    prior = Prior(mean=np.array([3.0, -1.3]), covariance=np.diag([0.01, 1e6]))
    free = least_squares(_residual, [1.5, -1.0])
    tied = least_squares(_residual, [1.5, -1.0], prior=prior)
    assert abs(tied.x[0] - 3.0) < abs(free.x[0] - 3.0)
    assert tied.covariance[0, 0] < free.covariance[0, 0]
    # Data residuals only, not prior rows.
    assert tied.residuals.shape == T.shape


@pytest.mark.req("7.1")
def test_weights_diagonal_and_full_agree() -> None:
    w = np.linspace(1.0, 4.0, T.size)
    diag = least_squares(_residual, [1.5, -1.0], weights=w)
    full = least_squares(_residual, [1.5, -1.0], weights=np.diag(w))
    np.testing.assert_allclose(diag.x, full.x, rtol=1e-9)
    np.testing.assert_allclose(diag.covariance, full.covariance, rtol=1e-8)


@pytest.mark.req("7.4")
@pytest.mark.parametrize("method", ["lm", "gauss-newton"])
def test_rank_deficient_reports_rank_and_raises(method: str) -> None:
    def resid(p: Any) -> Any:
        return OBS - (p[0] + p[1]) * lk.exp(-T)

    with pytest.raises(SingularMatrixError) as info:
        least_squares(resid, [1.0, 1.0], method=method)  # type: ignore[arg-type]
    assert info.value.rank == 1


@pytest.mark.req("7.4")
def test_rank_deficient_with_prior_succeeds() -> None:
    def resid(p: Any) -> Any:
        return OBS - (p[0] + p[1]) * lk.exp(-T)

    prior = Prior(mean=np.array([1.0, 1.0]), covariance=np.eye(2))
    res = least_squares(resid, [0.0, 0.0], prior=prior)
    assert res.x.shape == (2,)
    assert np.all(np.isfinite(res.covariance))
    np.testing.assert_allclose(res.x[0], res.x[1], atol=1e-8)


@pytest.mark.req("7.1")
def test_non_convergence_carries_best_estimate() -> None:
    with pytest.raises(ConvergenceError) as info:
        least_squares(_residual, [1.5, -1.0], max_iterations=1, tol=1e-14)
    best = info.value.best_estimate
    assert isinstance(best, FitResult)
    assert info.value.iterations == 1
    assert best.iterations == 1
    assert np.all(np.isfinite(best.x))


@pytest.mark.req("7.1")
def test_bad_inputs() -> None:
    with pytest.raises(ValueError):
        least_squares(_residual, [1.0, 1.0], method="newton")  # type: ignore[arg-type]
    with pytest.raises(DimensionError):
        least_squares(_residual, [[1.0, 1.0]])
    with pytest.raises(DimensionError):
        least_squares(_residual, [1.0, 1.0], weights=np.ones(3))
    with pytest.raises(DimensionError):
        least_squares(_residual, [1.0, 1.0], jacobian=lambda p: np.ones((3, 2)))
    with pytest.raises(ValueError):
        least_squares(_residual, [1.0, 1.0], max_iterations=0)
    with pytest.raises(ValueError):
        least_squares(_residual, [1.0, np.nan])
