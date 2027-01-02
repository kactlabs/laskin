"""Unit tests for ``laskin.optimize.minimize`` (task 14.1, requirements 10.1 to 10.3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.errors import ConvergenceError, LaskinError
from laskin.optimize import Constraint, OptimizeResult, minimize


def _rosenbrock(p: Any) -> Any:
    return (1.0 - p[0]) ** 2 + 100.0 * (p[1] - p[0] ** 2) ** 2


def _quadratic(p: Any) -> Any:
    return (p[0] - 1.0) ** 2 + (p[1] + 2.0) ** 2


@pytest.mark.req("10.1")
@pytest.mark.parametrize(
    ("method", "fun", "x0", "expected"),
    [
        ("brent", lambda x: (x[0] - 2.0) ** 2 + 1.0, (0.0, 1.0), [2.0]),
        ("nelder-mead", _rosenbrock, [-1.2, 1.0], [1.0, 1.0]),
        ("bfgs", _rosenbrock, [-1.2, 1.0], [1.0, 1.0]),
        ("sqp", _rosenbrock, [-1.2, 1.0], [1.0, 1.0]),
    ],
)
def test_every_method_returns_the_common_result(
    method: str, fun: Any, x0: Any, expected: list[float]
) -> None:
    res = minimize(fun, x0, method=method)  # type: ignore[arg-type]
    assert isinstance(res, OptimizeResult)
    assert res.success
    assert isinstance(res.reason, str) and res.reason
    assert res.evaluations > 0
    np.testing.assert_allclose(res.x, expected, atol=1e-4)
    np.testing.assert_allclose(res.fun, fun(res.x), atol=1e-12)


@pytest.mark.req("10.1")
def test_linprog_returns_the_common_result() -> None:
    # minimize -x - 2y  s.t.  x + y <= 4, x <= 3, x, y >= 0
    res = minimize(
        np.array([-1.0, -2.0]),
        method="linprog",
        a_ub=[[1.0, 1.0]],
        b_ub=[4.0],
        bounds=([0.0, 0.0], [3.0, np.inf]),
    )
    assert isinstance(res, OptimizeResult)
    assert res.success
    np.testing.assert_allclose(res.x, [0.0, 4.0], atol=1e-8)
    np.testing.assert_allclose(res.fun, -8.0)
    assert res.evaluations >= 0


@pytest.mark.req("10.1")
def test_result_is_frozen() -> None:
    res = minimize(_quadratic, [0.0, 0.0], method="bfgs")
    with pytest.raises(AttributeError):
        res.success = False  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        res.x[0] = 5.0


@pytest.mark.req("10.2")
@pytest.mark.parametrize("method", ["bfgs", "sqp"])
def test_missing_gradient_comes_from_automatic_differentiation(method: str) -> None:
    calls: list[type] = []

    def fun(p: Any) -> Any:
        calls.append(type(p))
        return lk.exp(p[0]) - 2.0 * p[0] + p[1] ** 2

    res = minimize(fun, [0.0, 1.0], method=method)  # type: ignore[arg-type]
    assert any(c.__name__ == "Gradient" for c in calls)
    np.testing.assert_allclose(res.x, [np.log(2.0), 0.0], atol=1e-5)


@pytest.mark.req("10.2")
def test_given_gradient_is_used_and_no_seeding_happens() -> None:
    seen: list[type] = []

    def fun(p: NDArray[np.float64]) -> float:
        seen.append(type(p))
        return float((p[0] - 1.0) ** 2 + (p[1] + 2.0) ** 2)

    def jac(p: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([2.0 * (p[0] - 1.0), 2.0 * (p[1] + 2.0)])

    res = minimize(fun, [0.0, 0.0], method="bfgs", jac=jac)
    assert res.success
    assert all(t is np.ndarray for t in seen)


@pytest.mark.req("10.2")
def test_gradient_free_methods_get_plain_arrays() -> None:
    seen: list[type] = []

    def fun(p: Any) -> float:
        seen.append(type(p))
        return float(np.sum((p - 1.0) ** 2))

    minimize(fun, [0.0, 0.0], method="nelder-mead")
    assert set(seen) == {np.ndarray}


@pytest.mark.req("10.2")
def test_sqp_constraint_jacobian_is_automatic() -> None:
    circle = Constraint(lambda p: 1.0 - p[0] ** 2 - p[1] ** 2, "ineq")
    res = minimize(lambda p: -p[0] - p[1], [0.0, 0.0], method="sqp", constraints=[circle])
    assert res.success
    np.testing.assert_allclose(res.x, [np.sqrt(0.5)] * 2, atol=1e-5)


@pytest.mark.req("10.3")
def test_successful_result_meets_constraints_within_tolerance() -> None:
    eq = Constraint(lambda p: p[0] + p[1] - 1.0, "eq")
    ineq = Constraint(lambda p: p[0] - 0.25, "ineq")
    res = minimize(_quadratic, [0.0, 0.0], method="sqp", constraints=[eq, ineq], bounds=(-5, 5))
    assert res.success
    assert abs(res.x.sum() - 1.0) <= 1e-6
    assert res.x[0] >= 0.25 - 1e-6


@pytest.mark.req("10.3")
def test_violation_sets_success_false_with_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize as so

    real = so.minimize

    def lying(*args: Any, **kwargs: Any) -> Any:
        out = real(*args, **kwargs)
        out.x = np.array([10.0, 10.0])  # infeasible point, success flag left True
        out.success = True
        return out

    monkeypatch.setattr(so, "minimize", lying)
    circle = Constraint(lambda p: 1.0 - p[0] ** 2 - p[1] ** 2, "ineq")
    res = minimize(_quadratic, [0.0, 0.0], method="sqp", constraints=[circle])
    assert not res.success
    assert "constraint" in res.reason
    assert "violat" in res.reason


@pytest.mark.req("10.3")
def test_bounds_violation_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize as so

    real = so.minimize

    def lying(*args: Any, **kwargs: Any) -> Any:
        out = real(*args, **kwargs)
        out.x = np.array([10.0, 0.0])
        out.success = True
        return out

    monkeypatch.setattr(so, "minimize", lying)
    res = minimize(_quadratic, [0.0, 0.0], method="nelder-mead", bounds=(-1.0, 1.0))
    assert not res.success
    assert "bound" in res.reason


@pytest.mark.req("10.3")
def test_tolerance_is_the_requested_one() -> None:
    eq = Constraint(lambda p: p[0] - 1.0, "eq")
    loose = minimize(_quadratic, [0.0, 0.0], method="sqp", constraints=[eq], constraint_tol=1e-3)
    assert loose.success
    assert abs(loose.x[0] - 1.0) <= 1e-3


@pytest.mark.req("10.3")
def test_linprog_infeasible_reports_failure() -> None:
    res = minimize(
        np.array([1.0, 1.0]),
        method="linprog",
        a_ub=[[1.0, 1.0]],
        b_ub=[-1.0],
        bounds=([0.0, 0.0], [np.inf, np.inf]),
    )
    assert not res.success
    assert res.reason


@pytest.mark.req("10.1")
def test_unsuccessful_run_is_reported_not_raised() -> None:
    res = minimize(_rosenbrock, [-1.2, 1.0], method="bfgs", max_iterations=2)
    assert not res.success
    assert res.reason


@pytest.mark.req("10.1")
def test_brent_without_bracket_is_reported_as_failure() -> None:
    with np.errstate(all="ignore"):
        res = minimize(lambda x: -x[0], (0.0, 1.0), method="brent")
    assert not res.success
    assert "bracket" in res.reason


@pytest.mark.req("10.1")
@pytest.mark.parametrize("method", ["brent", "bfgs"])
def test_scipy_runtime_failure_becomes_laskin_error(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scipy.optimize as so

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("too many iterations")

    monkeypatch.setattr(so, "minimize_scalar", boom)
    monkeypatch.setattr(so, "minimize", boom)
    x0: Any = (0.0, 1.0) if method == "brent" else [0.5, 0.5]
    with pytest.raises(ConvergenceError) as info:
        minimize(_quadratic, x0, method=method)  # type: ignore[arg-type]
    assert isinstance(info.value, LaskinError)
    assert info.value.best_estimate is not None


@pytest.mark.req("10.1")
def test_linalg_failure_becomes_singular_matrix_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize as so

    from laskin.errors import SingularMatrixError

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(so, "minimize", boom)
    with pytest.raises(SingularMatrixError):
        minimize(_quadratic, [0.0, 0.0], method="bfgs")


@pytest.mark.req("10.1")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "newton"},
        {"method": "bfgs", "x0": None},
        {"method": "bfgs", "bounds": (0.0, 1.0)},
        {"method": "nelder-mead", "constraints": [Constraint(lambda p: p[0], "ineq")]},
        {"method": "brent", "x0": (1.0, 1.0)},
        {"method": "bfgs", "constraint_tol": -1.0},
        {"method": "bfgs", "x0": [np.nan, 0.0]},
    ],
)
def test_invalid_arguments_raise_value_error(kwargs: dict[str, Any]) -> None:
    args: dict[str, Any] = {"x0": [0.0, 0.0]}
    args.update(kwargs)
    with pytest.raises(ValueError):
        minimize(_quadratic, **args)


def test_constraint_kind_is_validated() -> None:
    with pytest.raises(ValueError, match="kind"):
        Constraint(lambda p: p, "maybe")  # type: ignore[arg-type]
