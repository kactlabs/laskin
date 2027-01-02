"""CMA-ES through ``minimize(method="cma-es")``."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.optimize import Constraint, OptimizeResult, minimize


def _sphere(p: NDArray[np.float64]) -> float:
    return float(np.sum((p - 1.0) ** 2))


def _rosenbrock(p: NDArray[np.float64]) -> float:
    return float(100.0 * (p[1] - p[0] ** 2) ** 2 + (1.0 - p[0]) ** 2)


@pytest.mark.req("10.1")
def test_sphere_returns_the_common_result() -> None:
    res = minimize(_sphere, [3.0, -2.0, 4.0], method="cma-es", rng=np.random.default_rng(1))
    assert isinstance(res, OptimizeResult)
    assert res.success
    assert res.evaluations > 0
    np.testing.assert_allclose(res.x, [1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(res.fun, _sphere(res.x), atol=1e-12)
    with pytest.raises(ValueError, match="read-only"):
        res.x[0] = 0.0


@pytest.mark.req("10.1")
def test_rosenbrock() -> None:
    res = minimize(
        _rosenbrock, [-1.2, 1.0], method="cma-es", rng=np.random.default_rng(3), sigma0=0.5
    )
    assert res.success
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-5)


@pytest.mark.req("17.3")
def test_same_seed_gives_same_result_and_different_seed_differs() -> None:
    a = minimize(_sphere, [3.0, -2.0], method="cma-es", rng=np.random.default_rng(7))
    b = minimize(_sphere, [3.0, -2.0], method="cma-es", rng=np.random.default_rng(7))
    c = minimize(_sphere, [3.0, -2.0], method="cma-es", rng=np.random.default_rng(8))
    np.testing.assert_array_equal(a.x, b.x)
    assert (a.fun, a.evaluations) == (b.fun, b.evaluations)
    assert a.evaluations != c.evaluations or not np.array_equal(a.x, c.x)


@pytest.mark.req("17.3")
def test_global_random_state_is_not_touched_and_rng_is_required() -> None:
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    minimize(_sphere, [3.0, -2.0], method="cma-es", rng=np.random.default_rng(1))
    assert np.random.random() == expected
    with pytest.raises(ValueError, match="rng"):
        minimize(_sphere, [3.0, -2.0], method="cma-es")


@pytest.mark.req("10.1")
def test_bounds_keep_every_evaluated_point_inside() -> None:
    seen: list[NDArray[np.float64]] = []

    def fun(p: NDArray[np.float64]) -> float:
        seen.append(p.copy())
        return _sphere(p)

    res = minimize(
        fun,
        [0.5, 0.5],
        method="cma-es",
        bounds=([-2.0, -2.0], [0.5, 2.0]),
        rng=np.random.default_rng(2),
    )
    assert res.success
    np.testing.assert_allclose(res.x, [0.5, 1.0], atol=1e-5)
    pts = np.array(seen)
    assert np.all(pts[:, 0] <= 0.5) and np.all(pts >= -2.0)


@pytest.mark.req("10.3")
def test_constraints_are_met_on_success() -> None:
    cons = [
        Constraint(lambda p: p[0] + p[1] - 1.0, "eq"),
        Constraint(lambda p: p[0] - 0.8, "ineq"),
    ]
    res = minimize(
        lambda p: float(np.sum(p**2)),
        [2.0, 2.0],
        method="cma-es",
        constraints=cons,
        rng=np.random.default_rng(4),
    )
    assert res.success
    assert abs(res.x[0] + res.x[1] - 1.0) <= 1e-6
    assert res.x[0] >= 0.8 - 1e-6
    np.testing.assert_allclose(res.x, [0.8, 0.2], atol=1e-4)


@pytest.mark.req("10.3")
def test_infeasible_problem_is_not_reported_as_success() -> None:
    cons = [Constraint(lambda p: p[0] - 5.0, "ineq")]  # needs x >= 5, but bounds stop at 1
    res = minimize(
        _sphere,
        [0.0, 0.0],
        method="cma-es",
        constraints=cons,
        bounds=([-1.0, -1.0], [1.0, 1.0]),
        rng=np.random.default_rng(4),
    )
    assert not res.success
    assert "constraint violated" in res.reason


@pytest.mark.req("10.1")
def test_iteration_limit_gives_success_false() -> None:
    res = minimize(
        _rosenbrock, [-1.2, 1.0], method="cma-es", max_iterations=3, rng=np.random.default_rng(0)
    )
    assert not res.success
    assert res.reason


@pytest.mark.req("10.1")
def test_invalid_arguments() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="sigma0"):
        minimize(_sphere, [0.0, 0.0], method="cma-es", sigma0=-1.0, rng=rng)
    with pytest.raises(ValueError, match="inside"):
        minimize(_sphere, [5.0, 0.0], method="cma-es", bounds=(-1.0, 1.0), rng=rng)
    with pytest.raises(ValueError, match="rng"):
        minimize(_sphere, [0.0, 0.0], method="bfgs", rng=rng)
