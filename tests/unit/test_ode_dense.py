"""Unit tests for the dense-output interpolants and ``DenseSolution`` (task 7.1)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, Hessian, variables
from laskin.ode import DenseSolution, DormandPrince54, DormandPrince853, ODEResult, RungeKutta4
from laskin.ode._interpolants import Segment

Vec = NDArray[np.float64]


def oscillator(t: float, y: Vec) -> Vec:
    return np.array([y[1], -y[0]])


def exact(t: float) -> Vec:
    return np.array([math.cos(t), -math.sin(t)])


def decay_with_k(t: float, s: Any) -> Any:
    """State ``s = [y, k]`` with ``y' = -k y`` and ``k' = 0``."""
    return lk.concat([-s[1:2] * s[0:1], 0.0 * s[1:2]])


SOLVERS: list[Any] = [
    DormandPrince54(rtol=1e-10, atol=1e-12),
    DormandPrince853(rtol=1e-10, atol=1e-12),
    RungeKutta4(step=0.02),
]
# Measured interpolation errors on the oscillator over [0, 6], with a margin of about 5x.
TOLERANCE = {"DormandPrince54": 1e-6, "DormandPrince853": 1e-8, "RungeKutta4": 1e-6}


def _solve(solver: Any, span: tuple[float, float] = (0.0, 6.0)) -> Any:
    start = exact(span[0])
    return solver.solve(oscillator, span, start, dense=True)


def _sol(res: ODEResult) -> DenseSolution:
    assert res.sol is not None
    return res.sol


def _values(x: Any) -> list[float]:
    return [float(v) for v in np.asarray(x).ravel()]


# --- shapes and accuracy -----------------------------------------------------------------


@pytest.mark.req("5.1")
@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_dense_solution_is_returned_and_accurate(solver: Any) -> None:
    res = _solve(solver)
    sol = res.sol
    assert isinstance(sol, DenseSolution)
    assert (sol.t_min, sol.t_max) == (0.0, 6.0)
    times = np.linspace(0.0, 6.0, 601)
    values = sol(times)
    expected = np.array([exact(t) for t in times])
    assert np.max(np.abs(values - expected)) < TOLERANCE[type(solver).__name__]


@pytest.mark.req("5.1")
@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_dense_solution_matches_the_integration_at_the_ends(solver: Any) -> None:
    res = _solve(solver)
    assert res.sol(0.0) == pytest.approx(exact(0.0), abs=1e-14)
    assert res.sol(6.0) == pytest.approx(res.y, abs=1e-13)


@pytest.mark.req("5.1")
@pytest.mark.parametrize("solver", SOLVERS[:2], ids=lambda s: type(s).__name__)
def test_dense_solution_is_continuous_at_step_boundaries(solver: Any) -> None:
    sol = _solve(solver).sol
    edges = sol._edges[1:-1]
    assert len(edges) > 2
    eps = 1e-13
    for edge in edges:
        assert sol(edge - eps) == pytest.approx(sol(edge + eps), abs=1e-10)


@pytest.mark.req("5.1")
def test_backward_integration_gives_dense_solution() -> None:
    res = _solve(DormandPrince853(rtol=1e-10, atol=1e-12), (6.0, 0.0))
    sol = res.sol
    assert (sol.t_min, sol.t_max) == (0.0, 6.0)
    for t in (0.0, 0.3, 2.5, 5.99, 6.0):
        assert sol(t) == pytest.approx(exact(t), abs=1e-8)


@pytest.mark.req("5.1")
def test_zero_length_span() -> None:
    y0 = np.array([1.0, 2.0])
    sol = _sol(DormandPrince54().solve(oscillator, (1.0, 1.0), y0, dense=True))
    assert (sol.t_min, sol.t_max) == (1.0, 1.0)
    assert sol(1.0) == pytest.approx(y0)
    assert sol([1.0, 1.0]).shape == (2, 2)


@pytest.mark.req("5.1")
def test_dense_is_none_unless_requested() -> None:
    res = DormandPrince54().solve(oscillator, (0.0, 1.0), exact(0.0))
    assert res.sol is None


@pytest.mark.req("5.1")
def test_dense_output_does_not_change_the_result() -> None:
    plain = DormandPrince853().solve(oscillator, (0.0, 3.0), exact(0.0))
    dense = DormandPrince853().solve(oscillator, (0.0, 3.0), exact(0.0), dense=True)
    assert np.array_equal(plain.y, dense.y)
    assert plain.n_steps == dense.n_steps


@pytest.mark.req("5.1")
def test_interpolant_orders() -> None:
    """Error at step midpoints of the fixed-step RK4 falls by 2**4 when the step is halved."""

    def midpoint_error(step: float) -> float:
        res = RungeKutta4(step=step).solve(oscillator, (0.0, 2.0), exact(0.0), dense=True)
        sol = _sol(res)
        mids = np.arange(0.5 * step, 2.0, step)
        return float(np.max(np.abs(sol(mids) - np.array([exact(t) for t in mids]))))

    ratio = midpoint_error(0.2) / midpoint_error(0.1)
    assert 12.0 < ratio < 20.0


# --- scalar and array times --------------------------------------------------------------


@pytest.mark.req("5.2")
@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_scalar_and_array_time_shapes(solver: Any) -> None:
    sol = _solve(solver).sol
    assert sol(1.5).shape == (2,)
    assert sol(np.float64(1.5)).shape == (2,)
    assert sol(np.array(1.5)).shape == (2,)
    assert sol([0.5, 1.0, 1.5]).shape == (3, 2)
    assert sol(np.array([2.0])).shape == (1, 2)
    assert sol(np.array([])).shape == (0, 2)
    assert sol([3.0, 1.0, 2.0])[0] == pytest.approx(sol(3.0))  # unsorted times are accepted
    assert sol([3.0, 1.0, 2.0])[1] == pytest.approx(sol(1.0))


@pytest.mark.req("5.2")
def test_times_must_be_at_most_one_dimensional() -> None:
    sol = _solve(DormandPrince54()).sol
    with pytest.raises(ValueError, match="1-D"):
        sol(np.zeros((2, 2)))


# --- errors outside the span -------------------------------------------------------------


@pytest.mark.req("5.3")
@pytest.mark.parametrize("bad", [-1e-9, 6.0 + 1e-9, 7.0, -3.0, math.nan, math.inf])
def test_time_outside_the_span_raises(bad: float) -> None:
    sol = _solve(DormandPrince54()).sol
    with pytest.raises(ValueError, match="span"):
        sol(bad)
    with pytest.raises(ValueError, match="span"):
        sol([1.0, bad])


@pytest.mark.req("5.3")
def test_invalid_side_raises() -> None:
    sol = _solve(DormandPrince54()).sol
    with pytest.raises(ValueError, match="side"):
        sol(1.0, side="middle")


# --- side ---------------------------------------------------------------------------------


def _jump_solution(direction: float) -> DenseSolution:
    """Two constant segments, [0, 1] with value 1 and [1, 2] with value 5, in time order."""
    a = Segment(0.0, 1.0, 0.0, 1.0, [np.array([1.0])], [np.zeros((1, 1))])
    b = Segment(1.0, 2.0, 1.0, 1.0, [np.array([5.0])], [np.zeros((1, 1))])
    return DenseSolution._from_segments([a, b] if direction > 0 else [b, a], direction)


@pytest.mark.req("5.4")
def test_side_selects_the_segment_after_or_before_in_integration_order() -> None:
    fwd = _jump_solution(1.0)
    assert fwd(1.0)[0] == 5.0
    assert fwd(1.0, side="after")[0] == 5.0
    assert fwd(1.0, side="before")[0] == 1.0
    assert _values(fwd([0.0, 1.0, 2.0], side="before")) == [1.0, 1.0, 5.0]
    assert _values(fwd([0.0, 1.0, 2.0])) == [1.0, 5.0, 5.0]
    bwd = _jump_solution(-1.0)
    assert bwd(1.0)[0] == 1.0  # after, in integration order (backward), is the earlier time
    assert bwd(1.0, side="before")[0] == 5.0
    assert _values(bwd([0.0, 2.0])) == [1.0, 5.0]


# --- derivative types --------------------------------------------------------------------


@pytest.mark.req("5.5")
@pytest.mark.parametrize(
    "solver",
    [DormandPrince54(rtol=1e-11, atol=1e-13), DormandPrince853(rtol=1e-11, atol=1e-13)],
    ids=lambda s: type(s).__name__,
)
def test_gradient_dense_output(solver: Any) -> None:
    y0, k = 1.5, 0.7
    res = solver.solve(decay_with_k, (0.0, 2.0), variables([y0, k]), dense=True)
    sol = _sol(res)
    s = sol(1.3)
    assert isinstance(s, Gradient)
    assert s.value.shape == (2,)
    assert s.deriv.shape == (2, 2)
    e = math.exp(-k * 1.3)
    assert s.value[0] == pytest.approx(y0 * e, abs=1e-8)
    assert s.deriv[0] == pytest.approx([e, -1.3 * y0 * e], abs=1e-7)
    times = np.array([0.0, 0.4, 1.3, 2.0])
    many = sol(times)
    assert isinstance(many, Gradient)
    assert many.value.shape == (4, 2)
    assert many.deriv.shape == (4, 2, 2)
    plain = solver.solve(decay_with_k, (0.0, 2.0), np.array([y0, k]), dense=True).sol
    assert many.value == pytest.approx(plain(times), abs=1e-14)
    assert many.deriv[-1] == pytest.approx(res.y.deriv, abs=1e-12)


@pytest.mark.req("5.5")
def test_hessian_dense_output() -> None:
    y0, k = 1.5, 0.7
    solver = DormandPrince853(rtol=1e-11, atol=1e-13)
    res = solver.solve(decay_with_k, (0.0, 2.0), variables([y0, k], order=2), dense=True)
    t = 1.1
    s = _sol(res)(t)
    assert isinstance(s, Hessian)
    assert s.second.shape == (2, 2, 2)
    e = math.exp(-k * t)
    assert s.second[0, 1, 1] == pytest.approx(t * t * y0 * e, abs=1e-6)
    many = _sol(res)([0.0, t])
    assert isinstance(many, Hessian)
    assert many.second.shape == (2, 2, 2, 2)
    assert many.second[1] == pytest.approx(s.second, abs=1e-14)


@pytest.mark.req("5.5")
def test_rk4_gradient_dense_output() -> None:
    res = RungeKutta4(step=0.01).solve(decay_with_k, (0.0, 1.0), variables([1.0, 0.5]), dense=True)
    s = _sol(res)(0.555)
    assert isinstance(s, Gradient)
    assert s.value[0] == pytest.approx(math.exp(-0.5 * 0.555), abs=1e-8)
    assert s.deriv[0, 1] == pytest.approx(-0.555 * math.exp(-0.5 * 0.555), abs=1e-7)


@pytest.mark.req("5.5")
def test_result_of_dense_call_is_independent_of_the_solution() -> None:
    sol = _solve(DormandPrince54()).sol
    a = sol(1.0)
    a[0] = 99.0
    assert sol(1.0)[0] == pytest.approx(math.cos(1.0), abs=1e-6)


def test_segments_are_read_only() -> None:
    sol = _solve(DormandPrince853()).sol
    seg = sol._segments[0]
    assert not seg.y_old[0].flags.writeable
    assert not seg.coefficients[0].flags.writeable
