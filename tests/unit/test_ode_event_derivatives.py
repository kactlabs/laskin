"""Unit tests for derivatives through events (task 8.4).

Every test differentiates a run with events two ways: with a ``Gradient`` state and against
central finite differences of plain runs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, variables
from laskin.errors import ConvergenceError
from laskin.ode import (
    Action,
    DormandPrince54,
    DormandPrince853,
    Event,
    EventRecord,
    ODEResult,
    RungeKutta4,
)

Vec = NDArray[np.float64]

# State s = [x, v, k, c]: an oscillator x'' = -k x whose parameters k and c are carried as
# constant state components, so the derivatives with respect to them are tracked.
P0 = np.array([1.0, 0.2, 2.0, 0.3])
TOL = 1e-13  # event time tolerance, small enough for finite differences
FD_STEP = 1e-5


def oscillator(t: float, s: Any) -> Any:
    return lk.concat([s[1:2], -s[2:3] * s[0:1], 0.0 * s[2:3], 0.0 * s[3:4]])


def switching(t: float, s: Any) -> Any:
    """Oscillator whose stiffness triples below the level ``c``."""
    factor = 1.0 if s[0] > s[3] else 3.0
    return lk.concat([s[1:2], -factor * s[2:3] * s[0:1], 0.0 * s[2:3], 0.0 * s[3:4]])


def kick(t: float, s: Any) -> Any:
    """Restitution with a time-dependent impulse."""
    return lk.concat([s[0:1], -0.8 * s[1:2] + 0.1 * np.sin(t), s[2:3], s[3:4]])


def crossing(action: Action) -> Event:
    return Event(
        function=lambda t, s: s[0] - s[3],
        direction="decreasing",
        action=action,
        reset=kick if action is Action.RESET_STATE else None,
        time_tolerance=TOL,
    )


def solver() -> DormandPrince853:
    return DormandPrince853(rtol=1e-12, atol=1e-13)


def run(p: Any, action: Action, rhs: Any, span: tuple[float, float]) -> ODEResult:
    return solver().solve(rhs, span, p, events=[crossing(action)])


def record_state(res: ODEResult, which: str) -> Vec:
    rec = res.events[0]
    return np.asarray(rec.y_before if which == "before" else rec.y_after)


def central(fn: Any, p: Vec) -> Vec:
    """Central differences of ``fn(p)`` (any array shape), parameter axis last."""
    cols = []
    for i in range(p.size):
        d = np.zeros_like(p)
        d[i] = FD_STEP
        cols.append((np.asarray(fn(p + d)) - np.asarray(fn(p - d))) / (2.0 * FD_STEP))
    return np.stack(cols, axis=-1)


def assert_close(a: Any, b: Any) -> None:
    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


CASES = [
    (Action.STOP, oscillator, (0.0, 3.0)),
    (Action.CONTINUE, oscillator, (0.0, 3.0)),
    (Action.RESET_STATE, oscillator, (0.0, 3.0)),
    (Action.RESET_DERIVATIVES, switching, (0.0, 2.0)),
]


def _ids(case: Any) -> str:
    return str(case[0].name)


@pytest.mark.req("4.7")
@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_final_state_derivatives_match_finite_differences(case: Any) -> None:
    action, rhs, span = case
    res = run(variables(P0), action, rhs, span)
    assert isinstance(res.y, Gradient)
    plain = run(P0, action, rhs, span)
    assert len(res.events) == len(plain.events) >= 1
    assert np.array_equal(res.y.value, plain.y)
    assert res.t == plain.t
    assert_close(res.y.deriv, central(lambda p: run(p, action, rhs, span).y, P0))


@pytest.mark.req("4.7")
@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_event_time_derivative_matches_finite_differences(case: Any) -> None:
    action, rhs, span = case
    res = run(variables(P0), action, rhs, span)
    rec = res.events[0]
    assert rec.t_derivative is not None
    assert rec.t_derivative.shape == (4,)
    assert_close(rec.t_derivative, central(lambda p: run(p, action, rhs, span).events[0].t, P0))
    if action is Action.STOP:
        assert res.t_derivative is not None
        assert np.array_equal(res.t_derivative, rec.t_derivative)
    else:
        assert res.t_derivative is None


@pytest.mark.req("4.7")
@pytest.mark.parametrize("case", CASES, ids=_ids)
@pytest.mark.parametrize("which", ["before", "after"])
def test_recorded_states_carry_derivatives(case: Any, which: str) -> None:
    action, rhs, span = case
    res = run(variables(P0), action, rhs, span)
    rec = res.events[0]
    state = rec.y_before if which == "before" else rec.y_after
    assert isinstance(state, Gradient)
    expected = central(lambda p: record_state(run(p, action, rhs, span), which), P0)
    assert_close(state.deriv, expected)
    plain = run(P0, action, rhs, span).events[0]
    assert rec.t == plain.t
    assert np.array_equal(
        state.value, np.asarray(plain.y_before if which == "before" else plain.y_after)
    )


@pytest.mark.req("4.7")
def test_stop_result_is_the_state_at_the_moving_event_time() -> None:
    res = run(variables(P0), Action.STOP, oscillator, (0.0, 3.0))
    assert res.status == "stopped_by_event"
    rec = res.events[0]
    assert isinstance(res.y, Gradient)
    assert isinstance(rec.y_after, Gradient)
    assert np.array_equal(res.y.deriv, rec.y_after.deriv)
    # The event function g = x - c stays zero at the moving event time, so the derivatives
    # of x and c agree there.
    assert_close(res.y.deriv[0] - res.y.deriv[3], np.zeros(4))


@pytest.mark.req("4.7")
def test_reset_derivatives_includes_the_change_in_dynamics() -> None:
    res = solver().solve(
        switching,
        (0.0, 2.0),
        variables(P0),
        events=[crossing(Action.RESET_DERIVATIVES)],
        dense=True,
    )
    assert res.sol is not None
    rec = res.events[0]
    assert rec.t_derivative is not None
    before = res.sol(rec.t, side="before")
    after = res.sol(rec.t, side="after")
    assert isinstance(before, Gradient) and isinstance(after, Gradient)
    # At fixed time the derivatives jump by (f- - f+) dt*, and only in the component whose
    # dynamics changed: v' goes from -k x to -3 k x with x = c at the event.
    jump = after.deriv - before.deriv
    np.testing.assert_allclose(jump[0], 0.0, atol=1e-10)
    assert np.max(np.abs(jump[1])) > 1e-3
    assert_close(jump[1], 2.0 * P0[2] * P0[3] * rec.t_derivative)


@pytest.mark.req("4.7")
@pytest.mark.parametrize(
    "make", [lambda: DormandPrince54(rtol=1e-11, atol=1e-12), lambda: RungeKutta4(0.005)]
)
def test_other_solvers_match_finite_differences(make: Any) -> None:
    def go(p: Any) -> ODEResult:
        out: ODEResult = make().solve(
            oscillator, (0.0, 3.0), p, events=[crossing(Action.RESET_STATE)]
        )
        return out

    res = go(variables(P0))
    assert isinstance(res.y, Gradient)
    assert_close(res.y.deriv, central(lambda p: go(p).y, P0))


@pytest.mark.req("4.7")
def test_backward_integration_matches_finite_differences() -> None:
    p0 = np.array([0.2, -0.7, 2.0, 0.4])
    ev = Event(
        function=lambda t, s: s[0] - s[3],
        direction="decreasing",
        action=Action.RESET_STATE,
        reset=kick,
        time_tolerance=TOL,
    )

    def go(p: Any) -> ODEResult:
        return solver().solve(oscillator, (0.0, -2.0), p, events=[ev])

    res = go(variables(p0))
    assert isinstance(res.y, Gradient)
    assert len(res.events) >= 1
    assert_close(res.y.deriv, central(lambda p: go(p).y, p0))


@pytest.mark.req("4.7")
def test_dense_output_is_differentiable_away_from_the_event() -> None:
    res = solver().solve(
        oscillator,
        (0.0, 3.0),
        variables(P0),
        events=[crossing(Action.RESET_STATE)],
        dense=True,
    )
    assert res.sol is not None
    t_mid = 0.4
    got = res.sol(t_mid)
    assert isinstance(got, Gradient)
    expected = central(
        lambda p: solver().solve(oscillator, (0.0, t_mid), p).y,
        P0,
    )
    assert_close(got.deriv, expected)


@pytest.mark.req("4.7")
def test_event_record_time_derivative_defaults_to_none() -> None:
    rec = EventRecord(Event(function=lambda t, y: t), 1.0, np.zeros(1), np.zeros(1))
    assert rec.t_derivative is None
    res = solver().solve(oscillator, (0.0, 1.0), P0, events=[crossing(Action.STOP)])
    assert res.t_derivative is None
    assert all(r.t_derivative is None for r in res.events)


# --- Requirement 4.8 -----------------------------------------------------------------------


def cubic(t: float, s: Any) -> Any:
    """x' = 3 (t - 1/2)^2, so x - 1/2 = (t - 1/2)^3 has a zero slope at its zero."""
    return np.array([3.0 * (t - 0.5) ** 2, 0.0])


@pytest.mark.req("4.8")
def test_zero_slope_at_the_event_raises_convergence_error() -> None:
    event = Event(function=lambda t, s: s[0] - 0.5)
    x0 = np.array([0.375, 1.0])
    plain = DormandPrince853().solve(cubic, (0.0, 1.0), x0, events=[event])
    assert len(plain.events) == 1  # the crossing itself is found with plain arrays
    with pytest.raises(ConvergenceError, match="event"):
        DormandPrince853().solve(cubic, (0.0, 1.0), variables(x0), events=[event])


@pytest.mark.req("4.8")
def test_convergence_error_carries_the_event_time() -> None:
    event = Event(function=lambda t, s: s[0] - 0.5, action=Action.STOP)
    with pytest.raises(ConvergenceError) as info:
        DormandPrince853().solve(
            cubic, (0.0, 1.0), variables(np.array([0.375, 1.0])), events=[event]
        )
    t_event, _ = info.value.best_estimate
    assert t_event == pytest.approx(0.5, abs=1e-4)


# --- Requirement 4.9 -----------------------------------------------------------------------


@pytest.mark.req("4.9")
@pytest.mark.parametrize("action", list(Action))
def test_hessian_with_events_is_rejected_before_integrating(action: Action) -> None:
    calls: list[float] = []

    def rhs(t: float, s: Any) -> Any:
        calls.append(t)
        return oscillator(t, s)

    with pytest.raises(NotImplementedError, match="Hessian"):
        solver().solve(rhs, (0.0, 1.0), variables(P0, order=2), events=[crossing(action)])
    assert calls == []


@pytest.mark.req("4.9")
def test_hessian_without_events_still_works() -> None:
    res = solver().solve(oscillator, (0.0, 0.5), variables(P0, order=2))
    assert res.status == "finished"
