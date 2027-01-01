"""Unit tests for step-size control and ``solve`` (task 6.2)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.errors import ConvergenceError, StepSizeError
from laskin.ode import DormandPrince54, DormandPrince853, ODEResult, RungeKutta4

Vec = NDArray[np.float64]
Adaptive = type[DormandPrince54] | type[DormandPrince853]
ADAPTIVE: list[Adaptive] = [DormandPrince54, DormandPrince853]


def decay(t: float, y: Vec) -> Vec:
    return -y


def oscillator(t: float, y: Vec) -> Vec:
    return np.array([y[1], -y[0]])


# --- forward and backward ----------------------------------------------------------------


@pytest.mark.req("3.1")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_forward_accuracy(cls: Adaptive) -> None:
    res = cls(rtol=1e-9, atol=1e-12).solve(oscillator, (0.0, 10.0), np.array([1.0, 0.0]))
    assert res.status == "finished"
    assert res.t == 10.0
    assert res.y == pytest.approx([math.cos(10.0), -math.sin(10.0)], abs=1e-6)
    assert res.n_steps > 0
    assert res.n_evaluations > 0
    assert res.events == ()
    assert res.sol is None


@pytest.mark.req("3.1")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_backward_accuracy_and_round_trip(cls: Adaptive) -> None:
    solver = cls(rtol=1e-10, atol=1e-12)
    y0 = np.array([1.0, 0.5])
    fwd = solver.solve(oscillator, (0.0, 3.0), y0)
    back = solver.solve(oscillator, (3.0, 0.0), fwd.y)
    assert back.t == 0.0
    assert back.y == pytest.approx(y0, abs=1e-7)
    neg = solver.solve(decay, (0.0, -2.0), np.array([1.0]))
    assert neg.y[0] == pytest.approx(math.exp(2.0), rel=1e-7)


@pytest.mark.req("3.1")
def test_zero_length_span_returns_initial_state() -> None:
    res = DormandPrince54().solve(decay, (1.0, 1.0), np.array([2.0]))
    assert res.t == 1.0
    assert res.y[0] == 2.0
    assert res.n_steps == 0


# --- tolerances --------------------------------------------------------------------------


@pytest.mark.req("3.2")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_tighter_tolerance_gives_smaller_error(cls: Adaptive) -> None:
    exact = np.array([math.cos(5.0), -math.sin(5.0)])
    errs = []
    for tol in (1e-4, 1e-8):
        res = cls(rtol=tol, atol=tol).solve(oscillator, (0.0, 5.0), np.array([1.0, 0.0]))
        errs.append(float(np.max(np.abs(res.y - exact))))
    assert errs[1] < errs[0] / 10


@pytest.mark.req("3.2")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_per_component_tolerances(cls: Adaptive) -> None:
    solver = cls(rtol=np.array([1e-9, 1e-9]), atol=[1e-11, 1e-11])
    res = solver.solve(oscillator, (0.0, 4.0), np.array([1.0, 0.0]))
    assert res.y == pytest.approx([math.cos(4.0), -math.sin(4.0)], abs=1e-6)


@pytest.mark.req("3.2")
def test_wrong_size_tolerance_is_rejected() -> None:
    solver = DormandPrince54(rtol=[1e-6, 1e-6, 1e-6])
    with pytest.raises(ValueError, match="rtol"):
        solver.solve(oscillator, (0.0, 1.0), np.array([1.0, 0.0]))


@pytest.mark.req("3.2")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"rtol": -1.0},
        {"atol": -1.0},
        {"rtol": 0.0, "atol": 0.0},
        {"first_step": 0.0},
        {"min_step": -1.0},
        {"max_step": 0.0},
        {"min_step": 2.0, "max_step": 1.0},
        {"max_evaluations": 0},
    ],
)
def test_invalid_parameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DormandPrince54(**kwargs)  # type: ignore[arg-type]


# --- step limits -------------------------------------------------------------------------


@pytest.mark.req("3.2")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_first_step_is_used(cls: Adaptive) -> None:
    times: list[float] = []

    def rhs(t: float, y: Vec) -> Vec:
        times.append(t)
        return -y

    cls(first_step=1e-3, rtol=1e-3, atol=1e-3).solve(rhs, (0.0, 1.0), np.array([1.0]))
    stages = 7 if cls is DormandPrince54 else 13
    assert max(times[:stages]) <= 1e-3 * (1 + 1e-12)


@pytest.mark.req("3.2")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_max_step_limits_every_step(cls: Adaptive) -> None:
    res = cls(max_step=0.1, rtol=1e-3, atol=1e-3).solve(decay, (0.0, 2.0), np.array([1.0]))
    assert res.n_steps >= 20


@pytest.mark.req("3.2")
def test_max_step_applies_backward() -> None:
    res = DormandPrince54(max_step=0.1, rtol=1e-3, atol=1e-3).solve(
        decay, (2.0, 0.0), np.array([1.0])
    )
    assert res.n_steps >= 20


@pytest.mark.req("3.6")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_min_step_raises_step_size_error_with_last_valid_state(
    cls: Adaptive,
) -> None:
    solver = cls(rtol=1e-13, atol=1e-13, min_step=0.5, first_step=0.6)
    with pytest.raises(StepSizeError) as info:
        solver.solve(decay, (0.0, 10.0), np.array([1.0]))
    err = info.value
    assert 0.0 <= err.time < 10.0
    assert err.state[0] == pytest.approx(math.exp(-err.time), rel=1e-6)
    assert err.partial_result == (err.time, err.state)


@pytest.mark.req("3.6")
def test_final_step_is_exempt_from_min_step() -> None:
    solver = DormandPrince54(rtol=1e-3, atol=1e-3, min_step=0.5, first_step=0.5)
    res = solver.solve(decay, (0.0, 1.1), np.array([1.0]))
    assert res.t == 1.1
    assert res.y[0] == pytest.approx(math.exp(-1.1), rel=1e-3)


@pytest.mark.req("3.6")
def test_step_below_float_spacing_raises() -> None:
    def rhs(t: float, y: Vec) -> Vec:
        return np.array([math.nan]) if t >= 1.0 else -y

    with pytest.raises(StepSizeError) as info:
        DormandPrince54().solve(rhs, (0.0, 2.0), np.array([1.0]))
    assert info.value.time < 1.0
    assert np.all(np.isfinite(info.value.state))


# --- non-finite handling -----------------------------------------------------------------


@pytest.mark.req("3.7")
@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_non_finite_step_is_rejected_and_retried(cls: Adaptive, bad: float) -> None:
    calls = 0

    def rhs(t: float, y: Vec) -> Vec:
        nonlocal calls
        calls += 1
        if calls == 4:
            return np.array([bad])
        return -y

    res = cls(rtol=1e-8, atol=1e-10).solve(rhs, (0.0, 2.0), np.array([1.0]))
    assert res.n_rejected >= 1
    assert res.y[0] == pytest.approx(math.exp(-2.0), rel=1e-6)


@pytest.mark.req("3.7")
def test_non_finite_step_is_retried_for_fixed_step_method() -> None:
    calls = 0

    def rhs(t: float, y: Vec) -> Vec:
        nonlocal calls
        calls += 1
        return np.array([math.nan]) if calls == 6 else -y

    res = RungeKutta4(step=0.1).solve(rhs, (0.0, 1.0), np.array([1.0]))
    assert res.n_rejected == 1
    assert res.y[0] == pytest.approx(math.exp(-1.0), rel=1e-5)


@pytest.mark.req("3.7")
def test_non_finite_initial_derivative_is_an_error() -> None:
    with pytest.raises(ValueError, match="not finite"):
        DormandPrince54().solve(lambda t, y: np.array([math.nan]), (0.0, 1.0), np.array([1.0]))


@pytest.mark.req("3.7")
def test_rhs_shape_mismatch_is_an_error() -> None:
    from laskin.errors import DimensionError

    with pytest.raises(DimensionError):
        DormandPrince54().solve(lambda t, y: np.zeros(3), (0.0, 1.0), np.array([1.0]))


# --- evaluation budget -------------------------------------------------------------------


@pytest.mark.req("3.2")
def test_max_evaluations_raises_convergence_error() -> None:
    solver = DormandPrince54(max_evaluations=50, rtol=1e-12, atol=1e-12)
    with pytest.raises(ConvergenceError) as info:
        solver.solve(oscillator, (0.0, 100.0), np.array([1.0, 0.0]))
    t, y = info.value.best_estimate
    assert 0.0 < t < 100.0
    assert y.shape == (2,)


@pytest.mark.req("3.2")
def test_n_evaluations_matches_rhs_calls() -> None:
    calls = 0

    def rhs(t: float, y: Vec) -> Vec:
        nonlocal calls
        calls += 1
        return -y

    res = DormandPrince853().solve(rhs, (0.0, 3.0), np.array([1.0]))
    assert res.n_evaluations == calls


# --- RK4 ---------------------------------------------------------------------------------


@pytest.mark.req("3.1")
def test_rk4_fixed_step_count_and_final_partial_step() -> None:
    res = RungeKutta4(step=0.1).solve(decay, (0.0, 1.0), np.array([1.0]))
    assert res.n_steps == 10
    assert res.n_evaluations == 40
    res = RungeKutta4(step=0.1).solve(decay, (0.0, 1.05), np.array([1.0]))
    assert res.t == 1.05
    assert res.n_steps == 11
    assert res.y[0] == pytest.approx(math.exp(-1.05), rel=1e-5)


@pytest.mark.req("3.1")
def test_rk4_backward() -> None:
    res = RungeKutta4(step=0.05).solve(decay, (1.0, 0.0), np.array([1.0]))
    assert res.y[0] == pytest.approx(math.e, rel=1e-5)


@pytest.mark.req("3.2")
def test_rk4_parameter_validation_and_evaluation_limit() -> None:
    with pytest.raises(ValueError):
        RungeKutta4(step=0.0)
    with pytest.raises(ValueError):
        RungeKutta4(step=-1.0)
    with pytest.raises(ConvergenceError):
        RungeKutta4(step=0.01, max_evaluations=20).solve(decay, (0.0, 1.0), np.array([1.0]))


# --- results and deferred features -------------------------------------------------------


@pytest.mark.req("17.4")
def test_result_is_immutable() -> None:
    res = DormandPrince54().solve(decay, (0.0, 1.0), np.array([1.0]))
    assert isinstance(res, ODEResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.t = 5.0  # type: ignore[misc]
    assert isinstance(res.y, np.ndarray)
    with pytest.raises(ValueError):
        res.y[0] = 3.0
    with pytest.raises((AttributeError, TypeError)):  # TypeError: frozen+slots on Python 3.12
        res.extra = 1  # type: ignore[attr-defined]


@pytest.mark.req("17.4")
def test_result_does_not_alias_initial_state() -> None:
    y0 = np.array([1.0])
    res = DormandPrince54().solve(decay, (0.0, 0.0), y0)
    y0[0] = 9.0
    assert res.y[0] == 1.0


@pytest.mark.parametrize("cls", [DormandPrince54, DormandPrince853])
def test_events_and_dense_are_not_implemented(cls: Adaptive) -> None:
    with pytest.raises(NotImplementedError):
        cls().solve(decay, (0.0, 1.0), np.array([1.0]), events=[object()])
    with pytest.raises(NotImplementedError):
        cls().solve(decay, (0.0, 1.0), np.array([1.0]), dense=True)
    with pytest.raises(NotImplementedError):
        RungeKutta4(step=0.1).solve(decay, (0.0, 1.0), np.array([1.0]), dense=True)


def test_initial_state_must_be_one_dimensional() -> None:
    with pytest.raises(ValueError, match="1-D"):
        DormandPrince54().solve(decay, (0.0, 1.0), np.array(1.0))


# --- DP8 error control -------------------------------------------------------------------


@pytest.mark.req("3.1")
def test_dp853_reaches_high_accuracy_on_kepler_like_problem() -> None:
    def rhs(t: float, y: Vec) -> Vec:
        r = float(np.hypot(y[0], y[1]))
        return np.array([y[2], y[3], -y[0] / r**3, -y[1] / r**3])

    y0 = np.array([1.0, 0.0, 0.0, 1.0])
    res = DormandPrince853(rtol=1e-12, atol=1e-12).solve(rhs, (0.0, 2 * math.pi), y0)
    assert res.y == pytest.approx(y0, abs=1e-9)
    loose = DormandPrince54(rtol=1e-12, atol=1e-12).solve(rhs, (0.0, 2 * math.pi), y0)
    assert res.n_evaluations < loose.n_evaluations
