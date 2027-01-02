"""Tests of Gragg-Bulirsch-Stoer and the Adams methods (task 24.2)."""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, Hessian, variables
from laskin.errors import ConvergenceError, StepSizeError
from laskin.ode import (
    Action,
    AdamsBashforth,
    AdamsMoulton,
    DormandPrince853,
    Event,
    GraggBulirschStoer,
    ODEResult,
)
from laskin.ode._kernels import extrapolate, midpoint_row
from laskin.ode._tableaux import (
    adams_bashforth_weights,
    adams_error_constant,
    adams_moulton_weights,
)

Vec = NDArray[np.float64]
Factory = Callable[..., Any]

FACTORIES: dict[str, Factory] = {
    "gbs": GraggBulirschStoer,
    "ab": AdamsBashforth,
    "am": AdamsMoulton,
}
METHODS = list(FACTORIES)

G = 9.80665
START = np.array([10.0, 1.0])
RETENTION = 0.8
T_END = 2.0
IMPACT_TIME = 1.5336945825
EXPECTED_JACOBIAN = np.array([[-0.21374849, -0.70086923], [1.25722647, 1.12820142]])

ECC = 0.3


def decay(t: float, y: Vec) -> Vec:
    return -y


def oscillator(t: float, y: Vec) -> Vec:
    return np.array([y[1], -y[0]])


def kepler_rhs(t: float, y: Any) -> Any:
    r = y[0:3]
    v = y[3:6]
    return lk.concat([v, -r / lk.norm(r) ** 3])


def kepler_start() -> Vec:
    """Perigee of an orbit with a = 1, mu = 1 and e = 0.3 in the x-y plane."""
    return np.array([1.0 - ECC, 0.0, 0.0, 0.0, math.sqrt((1.0 + ECC) / (1.0 - ECC)), 0.0])


def kepler_exact(t: Vec) -> Vec:
    mean = t
    big_e = mean + ECC * np.sin(mean)
    for _ in range(100):
        big_e = big_e - (big_e - ECC * np.sin(big_e) - mean) / (1.0 - ECC * np.cos(big_e))
    root = math.sqrt(1.0 - ECC * ECC)
    rate = 1.0 / (1.0 - ECC * np.cos(big_e))
    zero = np.zeros_like(t)
    return np.stack(
        [
            np.cos(big_e) - ECC,
            root * np.sin(big_e),
            zero,
            -rate * np.sin(big_e),
            rate * root * np.cos(big_e),
            zero,
        ],
        axis=1,
    )


def fall(t: float, s: Any) -> Any:
    return lk.concat([s[1:2], 0.0 * s[1:2] - G])


def rebound(t: float, s: Any) -> Any:
    return lk.concat([s[0:1], -RETENTION * s[1:2]])


def ground(action: Action) -> Event:
    return Event(
        function=lambda t, s: s[0],
        direction="decreasing",
        action=action,
        reset=rebound if action is Action.RESET_STATE else None,
        time_tolerance=1e-13,
    )


def tight(method: str) -> Any:
    return FACTORIES[method](rtol=1e-12, atol=1e-13)


# --- coefficients and order -----------------------------------------------------------------


@pytest.mark.req("3.1")
def test_adams_weights_match_the_published_tables() -> None:
    """Hairer, Norsett and Wanner, Solving ODEs I, Tables III.1.1 and III.1.2."""
    assert adams_bashforth_weights(1) == (1.0,)
    assert adams_bashforth_weights(2) == (1.5, -0.5)
    assert adams_bashforth_weights(4) == pytest.approx((55 / 24, -59 / 24, 37 / 24, -9 / 24))
    assert adams_moulton_weights(1) == (1.0,)
    assert adams_moulton_weights(2) == (0.5, 0.5)
    assert adams_moulton_weights(4) == pytest.approx((9 / 24, 19 / 24, -5 / 24, 1 / 24))
    assert adams_error_constant("bashforth", 4) == Fraction(251, 720)
    assert adams_error_constant("moulton", 4) == Fraction(-19, 720)


@pytest.mark.req("3.3")
@pytest.mark.parametrize("p", [2, 3, 5, 8])
def test_adams_weights_have_the_order_of_the_method(p: int) -> None:
    """A weight set of order p integrates every polynomial of degree p - 1 exactly."""
    for weights, nodes in (
        (adams_bashforth_weights(p), [-j for j in range(p)]),
        (adams_moulton_weights(p), [1 - j for j in range(p)]),
    ):
        for degree in range(p):
            exact = 1.0 / (degree + 1)
            terms = [w * float(x) ** degree for w, x in zip(weights, nodes, strict=True)]
            # Rounding of the weights is amplified by the size of the terms.
            slack = 1e-15 * sum(abs(v) for v in terms) + 1e-15
            assert sum(terms) == pytest.approx(exact, abs=slack)
        degree = p
        approx = sum(w * float(x) ** degree for w, x in zip(weights, nodes, strict=True))
        assert abs(approx - 1.0 / (degree + 1)) > 1e-4


def _fixed_rows(rows: int, steps: int, t_end: float) -> float:
    """Global error of GBS with a fixed step and a fixed number of rows, on an oscillator."""
    big_h = t_end / steps
    t = 0.0
    y = np.array([1.0, 0.0])
    for _ in range(steps):
        table: list[Any] = []
        f0 = oscillator(t, y)
        for j in range(1, rows + 1):
            y_end, _, ok = midpoint_row(oscillator, t, y, big_h, f0, 2 * j, False, lambda x: True)
            assert ok
            table = extrapolate(table, y_end, j)
        t, y = t + big_h, table[-1]
    return float(np.max(np.abs(y - np.array([math.cos(t_end), -math.sin(t_end)]))))


@pytest.mark.req("3.3")
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_extrapolation_with_fixed_rows_converges_with_order_2j(rows: int) -> None:
    """With ``j`` rows and a fixed step, GBS is a one-step method of order ``2 j``."""
    coarse = _fixed_rows(rows, 20, 4.0)
    fine = _fixed_rows(rows, 40, 4.0)
    order = math.log2(coarse / fine)
    assert abs(order - 2 * rows) < 0.2


@pytest.mark.req("3.3")
@pytest.mark.parametrize("method", METHODS)
def test_error_falls_with_the_tolerance(method: str) -> None:
    errors = []
    for tol in (1e-5, 1e-8, 1e-11):
        res = FACTORIES[method](rtol=tol, atol=tol).solve(
            oscillator, (0.0, 10.0), np.array([1.0, 0.0])
        )
        errors.append(abs(res.y[0] - math.cos(10.0)) + abs(res.y[1] + math.sin(10.0)))
    # Each 1000-fold tighter tolerance gives at least a 100-fold smaller error. The Adams
    # methods control the local error per step, which accumulates over their many steps, so
    # their global error is about 100 times the tolerance here (DP8(5,3) about 2 times).
    assert errors[1] < errors[0] / 100.0
    assert errors[2] < errors[1] / 100.0
    assert errors[2] < 2e-9


@pytest.mark.req("3.3")
def test_adams_order_controls_the_method() -> None:
    steps = [
        AdamsMoulton(rtol=1e-9, atol=1e-9, order=p)
        .solve(oscillator, (0.0, 20.0), np.array([1.0, 0.0]))
        .n_steps
        for p in (2, 4, 8)
    ]
    assert steps[0] > steps[1] > steps[2]


# --- Kepler orbit ---------------------------------------------------------------------------


@pytest.mark.req("3.1")
@pytest.mark.parametrize("method", METHODS)
def test_kepler_orbit_over_three_periods(method: str) -> None:
    t_end = 3.0 * 2.0 * math.pi
    res = FACTORIES[method](rtol=1e-11, atol=1e-12).solve(kepler_rhs, (0.0, t_end), kepler_start())
    assert res.status == "finished"
    expected = kepler_exact(np.array([t_end]))[0]
    assert np.max(np.abs(res.y - expected)) < 1e-7


@pytest.mark.req("3.1")
@pytest.mark.parametrize("method", METHODS)
def test_kepler_energy_and_agreement_with_dormand_prince(method: str) -> None:
    res = FACTORIES[method](rtol=1e-11, atol=1e-12).solve(kepler_rhs, (0.0, 20.0), kepler_start())
    ref = DormandPrince853(rtol=1e-13, atol=1e-13).solve(kepler_rhs, (0.0, 20.0), kepler_start())
    assert np.max(np.abs(res.y - ref.y)) < 1e-7
    y = np.asarray(res.y)
    energy = 0.5 * float(y[3:] @ y[3:]) - 1.0 / float(np.linalg.norm(y[:3]))
    assert energy == pytest.approx(-0.5, abs=1e-8)


# --- forward and backward -------------------------------------------------------------------


@pytest.mark.req("3.1")
@pytest.mark.parametrize("method", METHODS)
def test_backward_integration_of_decay(method: str) -> None:
    res = tight(method).solve(decay, (2.0, 0.0), np.array([math.exp(-2.0)]))
    assert res.t == 0.0
    assert res.y[0] == pytest.approx(1.0, abs=1e-10)


@pytest.mark.req("3.1")
@pytest.mark.parametrize("method", METHODS)
def test_forward_then_backward_returns_to_the_start(method: str) -> None:
    solver = FACTORIES[method](rtol=1e-11, atol=1e-12)
    x0 = kepler_start()
    there = solver.solve(kepler_rhs, (0.0, 6.0), x0)
    back = solver.solve(kepler_rhs, (6.0, 0.0), np.asarray(there.y))
    assert np.max(np.abs(back.y - x0)) < 1e-7


# --- dense output ---------------------------------------------------------------------------


@pytest.mark.req("5.1")
@pytest.mark.parametrize("method", METHODS)
def test_dense_output_matches_the_analytic_orbit(method: str) -> None:
    res = FACTORIES[method](rtol=1e-11, atol=1e-12).solve(
        kepler_rhs, (0.0, 12.0), kepler_start(), dense=True
    )
    assert res.sol is not None
    times = np.linspace(0.0, 12.0, 997)
    got = np.asarray(res.sol(times))
    assert np.max(np.abs(got - kepler_exact(times))) < 1e-7
    assert np.max(np.abs(res.sol(12.0) - res.y)) < 1e-12


@pytest.mark.req("5.1")
@pytest.mark.parametrize("method", METHODS)
def test_dense_output_of_a_backward_run(method: str) -> None:
    res = FACTORIES[method](rtol=1e-11, atol=1e-12).solve(
        kepler_rhs, (5.0, 0.0), kepler_exact(np.array([5.0]))[0], dense=True
    )
    assert res.sol is not None
    times = np.linspace(0.0, 5.0, 301)
    assert np.max(np.abs(np.asarray(res.sol(times)) - kepler_exact(times))) < 1e-7


@pytest.mark.req("5.4")
@pytest.mark.parametrize("method", METHODS)
def test_dense_side_before_and_after_a_reset(method: str) -> None:
    res = tight(method).solve(
        fall, (0.0, T_END), START, events=[ground(Action.RESET_STATE)], dense=True
    )
    assert res.sol is not None
    t_hit = res.events[0].t
    before = np.asarray(res.sol(t_hit, side="before"))
    after = np.asarray(res.sol(t_hit, side="after"))
    assert before[1] == pytest.approx(-G * t_hit + 1.0, abs=1e-9)
    assert after[1] == pytest.approx(-RETENTION * before[1], abs=1e-9)
    assert abs(before[0]) < 1e-9


@pytest.mark.req("5.1")
@pytest.mark.parametrize("method", METHODS)
def test_dense_solution_of_zero_length_span(method: str) -> None:
    res = FACTORIES[method]().solve(decay, (1.0, 1.0), np.array([3.0]), dense=True)
    assert res.sol is not None
    assert res.sol(1.0)[0] == 3.0
    assert res.n_steps == 0


# --- events ---------------------------------------------------------------------------------


@pytest.mark.req("4.1")
@pytest.mark.parametrize("method", METHODS)
def test_bouncing_ball_impact_time(method: str) -> None:
    res = tight(method).solve(fall, (0.0, 5.0), START, events=[ground(Action.STOP)])
    assert res.status == "stopped_by_event"
    assert len(res.events) == 1
    assert abs(res.events[0].t - IMPACT_TIME) < 1e-9
    assert abs(res.t - IMPACT_TIME) < 1e-9


@pytest.mark.req("4.6")
@pytest.mark.parametrize("method", METHODS)
def test_bouncing_ball_reset_continues_after_the_bounce(method: str) -> None:
    res = tight(method).solve(fall, (0.0, T_END), START, events=[ground(Action.RESET_STATE)])
    tau = T_END - IMPACT_TIME
    v_after = -RETENTION * (1.0 - G * IMPACT_TIME)
    assert len(res.events) == 1
    assert res.y[0] == pytest.approx(v_after * tau - 0.5 * G * tau * tau, abs=1e-8)
    assert res.y[1] == pytest.approx(v_after - G * tau, abs=1e-8)


@pytest.mark.req("3.4")
@pytest.mark.parametrize("method", METHODS)
def test_derivatives_through_the_bounce(method: str) -> None:
    res = tight(method).solve(
        fall, (0.0, T_END), variables(START), events=[ground(Action.RESET_STATE)]
    )
    assert isinstance(res.y, Gradient)
    assert len(res.events) == 1
    np.testing.assert_allclose(res.y.deriv, EXPECTED_JACOBIAN, rtol=0.0, atol=1e-7)


@pytest.mark.req("3.4")
@pytest.mark.parametrize("method", METHODS)
def test_event_time_derivative_of_a_stopped_run(method: str) -> None:
    res = tight(method).solve(fall, (0.0, 5.0), variables(START), events=[ground(Action.STOP)])
    assert res.t_derivative is not None

    def t_hit(p: Vec) -> float:
        return (float(p[1]) + math.sqrt(float(p[1]) ** 2 + 2.0 * G * float(p[0]))) / G

    step = 1e-6
    fd = [
        (t_hit(START + d) - t_hit(START - d)) / (2.0 * step)
        for d in (np.array([step, 0.0]), np.array([0.0, step]))
    ]
    np.testing.assert_allclose(res.t_derivative, fd, atol=1e-7)


@pytest.mark.req("4.1")
@pytest.mark.parametrize("method", METHODS)
def test_continue_events_are_all_found_on_an_oscillator(method: str) -> None:
    ev = Event(function=lambda t, y: y[0], name="zero")
    res = FACTORIES[method](rtol=1e-11, atol=1e-12).solve(
        oscillator, (0.0, 10.0), np.array([1.0, 0.0]), events=[ev]
    )
    times = [r.t for r in res.events]
    assert len(times) == 3
    np.testing.assert_allclose(times, [math.pi / 2, 3 * math.pi / 2, 5 * math.pi / 2], atol=1e-8)


@pytest.mark.req("3.4")
@pytest.mark.parametrize("method", METHODS)
def test_reset_derivatives_restarts_the_history(method: str) -> None:
    """A change of dynamics at an event is followed exactly after the restart."""

    def rhs(t: float, y: Any) -> Any:
        return -y * (1.0 if float(_v(t)) < 1.0 else 2.0)

    ev = Event(function=lambda t, y: t - 1.0, action=Action.RESET_DERIVATIVES)
    res = tight(method).solve(rhs, (0.0, 2.0), np.array([1.0]), events=[ev])
    assert len(res.events) == 1
    assert res.y[0] == pytest.approx(math.exp(-1.0 - 2.0), abs=1e-9)


def _v(x: Any) -> float:
    return float(x.value if isinstance(x, Gradient) else x)


@pytest.mark.req("4.9")
@pytest.mark.parametrize("method", METHODS)
def test_events_with_hessian_raise_before_the_first_step(method: str) -> None:
    calls = 0

    def rhs(t: float, y: Any) -> Any:
        nonlocal calls
        calls += 1
        return fall(t, y)

    with pytest.raises(NotImplementedError):
        FACTORIES[method]().solve(
            rhs, (0.0, 1.0), variables(START, 2), events=[ground(Action.STOP)]
        )
    assert calls == 0


# --- derivative types -----------------------------------------------------------------------


@pytest.mark.req("3.5")
@pytest.mark.parametrize("method", METHODS)
def test_gradient_run_follows_the_plain_trajectory(method: str) -> None:
    solver = FACTORIES[method](rtol=1e-9, atol=1e-12)
    plain = solver.solve(kepler_rhs, (0.0, 5.0), kepler_start(), dense=True)
    tracked = solver.solve(kepler_rhs, (0.0, 5.0), variables(kepler_start()), dense=True)
    assert isinstance(tracked.y, Gradient)
    assert np.array_equal(tracked.y.value, plain.y)
    assert tracked.n_steps == plain.n_steps
    assert tracked.n_rejected == plain.n_rejected
    assert tracked.n_evaluations == plain.n_evaluations
    assert plain.sol is not None
    assert tracked.sol is not None
    probe = np.linspace(0.0, 5.0, 11)
    got = tracked.sol(probe)
    assert isinstance(got, Gradient)
    assert np.array_equal(got.value, plain.sol(probe))


@pytest.mark.req("3.5")
@pytest.mark.parametrize("method", METHODS)
def test_gradient_run_with_events_follows_the_plain_trajectory(method: str) -> None:
    solver = FACTORIES[method](rtol=1e-10, atol=1e-12)
    ev = [ground(Action.RESET_STATE)]
    plain = solver.solve(fall, (0.0, T_END), START, events=ev)
    tracked = solver.solve(fall, (0.0, T_END), variables(START), events=ev)
    assert isinstance(tracked.y, Gradient)
    assert isinstance(tracked.y, Gradient)
    # The derivatives through the event take extra right-hand-side evaluations, so only the
    # steps and values are compared.
    assert tracked.n_steps == plain.n_steps
    assert tracked.n_rejected == plain.n_rejected
    assert plain.events[0].t == tracked.events[0].t
    assert np.array_equal(tracked.y.value, plain.y)


@pytest.mark.req("3.4")
@pytest.mark.parametrize("method", METHODS)
def test_decay_sensitivity_and_hessian(method: str) -> None:
    def rhs(t: float, s: Any) -> Any:
        return lk.concat([-s[1:2] * s[0:1], 0.0 * s[1:2]])

    x0 = np.array([1.0, 0.7])
    solver = FACTORIES[method](rtol=1e-11, atol=1e-13)
    res = solver.solve(rhs, (0.0, 2.0), variables(x0))
    assert isinstance(res.y, Gradient)
    y_end = math.exp(-1.4)
    np.testing.assert_allclose(res.y.deriv[0], [math.exp(-1.4), -2.0 * y_end], rtol=0.0, atol=1e-8)
    hess = solver.solve(rhs, (0.0, 2.0), variables(x0, 2))
    assert isinstance(hess.y, Hessian)
    np.testing.assert_allclose(hess.y.second[0, 1, 1], 4.0 * y_end, atol=1e-7)


@pytest.mark.req("3.5")
@pytest.mark.parametrize("method", METHODS)
def test_derivative_error_control_is_off_by_default_and_changes_steps_when_on(
    method: str,
) -> None:
    kwargs = {"rtol": 1e-8, "atol": 1e-10}
    x0 = variables(kepler_start())
    default = FACTORIES[method](**kwargs).solve(kepler_rhs, (0.0, 8.0), x0)
    plain = FACTORIES[method](**kwargs).solve(kepler_rhs, (0.0, 8.0), kepler_start())
    controlled = FACTORIES[method](**kwargs, derivative_error_control=True).solve(
        kepler_rhs, (0.0, 8.0), x0
    )
    assert default.n_steps == plain.n_steps
    assert controlled.n_steps != default.n_steps


# --- limits, tolerances and errors ----------------------------------------------------------


@pytest.mark.req("3.2")
@pytest.mark.parametrize("method", METHODS)
def test_per_component_tolerances(method: str) -> None:
    solver = FACTORIES[method](rtol=np.array([1e-10, 1e-6]), atol=np.array([1e-12, 1e-8]))
    res = solver.solve(oscillator, (0.0, 5.0), np.array([1.0, 0.0]))
    assert res.y[0] == pytest.approx(math.cos(5.0), abs=1e-7)
    assert res.y[1] == pytest.approx(-math.sin(5.0), abs=1e-5)


@pytest.mark.req("3.2")
@pytest.mark.parametrize("method", METHODS)
def test_invalid_tolerances_and_steps_are_rejected(method: str) -> None:
    cls = FACTORIES[method]
    with pytest.raises(ValueError, match="rtol"):
        cls(rtol=-1.0)
    with pytest.raises(ValueError, match="positive"):
        cls(rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="first_step"):
        cls(first_step=-1.0)
    with pytest.raises(ValueError, match="min_step"):
        cls(min_step=2.0, max_step=1.0)
    with pytest.raises(ValueError, match="shape"):
        cls(rtol=np.array([1e-8, 1e-8, 1e-8])).solve(decay, (0.0, 1.0), np.array([1.0]))


@pytest.mark.req("3.2")
@pytest.mark.parametrize("cls", [AdamsBashforth, AdamsMoulton])
def test_invalid_adams_order(cls: Factory) -> None:
    for bad in (0, 13, -1):
        with pytest.raises(ValueError, match="order"):
            cls(order=bad)


@pytest.mark.req("3.2")
def test_invalid_gbs_rows() -> None:
    for bad in (1, 13):
        with pytest.raises(ValueError, match="max_rows"):
            GraggBulirschStoer(max_rows=bad)


@pytest.mark.req("3.2")
@pytest.mark.parametrize("method", METHODS)
def test_max_step_and_first_step(method: str) -> None:
    res = FACTORIES[method](rtol=1e-6, atol=1e-8, max_step=0.1, first_step=0.05).solve(
        decay, (0.0, 3.0), np.array([1.0]), dense=True
    )
    assert res.n_steps >= 30
    assert res.y[0] == pytest.approx(math.exp(-3.0), rel=1e-5)


@pytest.mark.req("3.2")
@pytest.mark.parametrize("method", METHODS)
def test_max_evaluations(method: str) -> None:
    with pytest.raises(ConvergenceError) as info:
        FACTORIES[method](rtol=1e-12, atol=1e-12, max_evaluations=60).solve(
            oscillator, (0.0, 100.0), np.array([1.0, 0.0])
        )
    t, y = info.value.best_estimate
    assert 0.0 < t < 100.0
    assert y.shape == (2,)


@pytest.mark.req("3.6")
@pytest.mark.parametrize("method", METHODS)
def test_step_below_minimum_raises_with_last_valid_state(method: str) -> None:
    def stiffish(t: float, y: Vec) -> Vec:
        return np.array([y[1], -900.0 * y[0]])

    solver = FACTORIES[method](rtol=1e-13, atol=1e-13, min_step=0.5, first_step=0.6)
    with pytest.raises(StepSizeError) as info:
        solver.solve(stiffish, (0.0, 10.0), np.array([1.0, 0.0]))
    err = info.value
    assert 0.0 <= err.time < 10.0
    assert err.state[0] == pytest.approx(math.cos(30.0 * err.time), abs=1e-5)
    assert err.partial_result == (err.time, err.state)


@pytest.mark.req("3.6")
@pytest.mark.parametrize("method", METHODS)
def test_step_below_float_spacing_raises(method: str) -> None:
    def rhs(t: float, y: Vec) -> Vec:
        return np.array([math.nan]) if t >= 1.0 else -y

    with pytest.raises(StepSizeError) as info:
        FACTORIES[method]().solve(rhs, (0.0, 2.0), np.array([1.0]))
    assert info.value.time < 1.0
    assert np.all(np.isfinite(info.value.state))


@pytest.mark.req("3.7")
@pytest.mark.parametrize("bad", [math.nan, math.inf])
@pytest.mark.parametrize("method", METHODS)
def test_non_finite_step_is_rejected_and_retried(method: str, bad: float) -> None:
    calls = 0

    def rhs(t: float, y: Vec) -> Vec:
        nonlocal calls
        calls += 1
        return np.array([bad]) if calls in (20, 40) else -y

    res = FACTORIES[method](rtol=1e-8, atol=1e-10).solve(rhs, (0.0, 2.0), np.array([1.0]))
    assert res.n_rejected >= 1
    assert res.y[0] == pytest.approx(math.exp(-2.0), rel=1e-6)


@pytest.mark.req("3.7")
@pytest.mark.parametrize("method", METHODS)
def test_non_finite_initial_derivative_is_an_error(method: str) -> None:
    with pytest.raises(ValueError, match="not finite"):
        FACTORIES[method]().solve(lambda t, y: np.array([math.nan]), (0.0, 1.0), np.array([1.0]))


@pytest.mark.req("3.7")
@pytest.mark.parametrize("method", METHODS)
def test_gradient_state_gives_a_result_with_gradient_values(method: str) -> None:
    def rhs(t: float, s: Any) -> Any:
        return -s

    res = FACTORIES[method]().solve(rhs, (0.0, 1.0), variables(np.array([1.0])))
    assert isinstance(res, ODEResult)
    assert isinstance(res.y, Gradient)
    assert res.y.value[0] == pytest.approx(math.exp(-1.0), rel=1e-8)


@pytest.mark.req("3.1")
@pytest.mark.parametrize("method", METHODS)
def test_result_is_immutable(method: str) -> None:
    res = FACTORIES[method]().solve(decay, (0.0, 1.0), np.array([1.0]))
    assert not res.y.flags.writeable
    with pytest.raises(AttributeError):
        res.t = 3.0
