"""Unit tests for the event actions, restarts and dense output across them (task 8.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.errors import DimensionError
from laskin.ode import (
    Action,
    DormandPrince54,
    DormandPrince853,
    Event,
    RungeKutta4,
)

Vec = NDArray[np.float64]

G = 9.80665


def ramp(t: float, y: Vec) -> Vec:
    """y' = 1, so y = y0 + t."""
    return np.ones_like(y)


def ball(t: float, y: Vec) -> Vec:
    return np.array([y[1], -G])


def bounce(e: float) -> Event:
    return Event(
        function=lambda t, y: y[0],
        direction="decreasing",
        max_check=0.05,  # a long step can hold a whole bounce
        action=Action.RESET_STATE,
        reset=lambda t, y: np.array([y[0], -e * y[1]]),
        name="bounce",
    )


# --- STOP --------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [DormandPrince54, DormandPrince853])
def test_stop_finishes_at_the_event(cls: Any) -> None:
    ev = Event(function=lambda t, y: y[0] - 0.5, action=Action.STOP, name="half")
    res = cls().solve(ramp, (0.0, 2.0), np.array([0.0]), events=[ev])
    assert res.status == "stopped_by_event"
    assert 0.5 <= res.t <= 0.5 + 1e-8
    assert res.y[0] == pytest.approx(res.t, abs=1e-12)
    [rec] = res.events
    assert rec.t == res.t
    assert rec.y_after[0] == rec.y_before[0]


def test_stop_only_on_wanted_direction() -> None:
    ev = Event(function=lambda t, y: y[0] - 0.5, action=Action.STOP, direction="decreasing")
    res = DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])
    assert res.status == "finished"
    assert res.t == 1.0


def test_continue_keeps_finished_status() -> None:
    ev = Event(function=lambda t, y: y[0] - 0.5)
    res = DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])
    assert res.status == "finished"
    assert len(res.events) == 1


@pytest.mark.req("5.4")
def test_stop_dense_solution_ends_at_the_event() -> None:
    ev = Event(function=lambda t, y: y[0] - 0.5, action=Action.STOP)
    res = RungeKutta4(0.3).solve(ramp, (0.0, 2.0), np.array([0.0]), events=[ev], dense=True)
    assert res.sol is not None
    assert res.sol.t_min == 0.0
    assert res.sol.t_max == res.t
    assert res.sol(res.t)[0] == pytest.approx(res.y[0], abs=1e-12)
    assert res.sol(0.25)[0] == pytest.approx(0.25, abs=1e-12)
    with pytest.raises(ValueError):
        res.sol(res.t + 0.1)


def test_stop_backward() -> None:
    ev = Event(function=lambda t, y: y[0] - 0.5, action=Action.STOP)
    res = DormandPrince853().solve(ramp, (1.0, -1.0), np.array([1.0]), events=[ev], dense=True)
    assert res.status == "stopped_by_event"
    assert 0.5 - 1e-8 <= res.t <= 0.5
    assert res.sol is not None
    assert (res.sol.t_min, res.sol.t_max) == (res.t, 1.0)


# --- RESET_STATE and restarts ------------------------------------------------------------


@pytest.mark.req("4.5")
def test_reset_state_applies_reset_and_continues() -> None:
    ev = Event(
        function=lambda t, y: y[0] - 0.5,
        direction="increasing",
        action=Action.RESET_STATE,
        reset=lambda t, y: y - 1.0,
    )
    res = DormandPrince853().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])
    [rec] = res.events
    assert rec.y_after[0] == pytest.approx(rec.y_before[0] - 1.0, abs=1e-15)
    assert res.status == "finished"
    assert res.t == 1.0
    assert res.y[0] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.req("4.5")
@pytest.mark.parametrize("action", [Action.RESET_STATE, Action.RESET_DERIVATIVES])
@pytest.mark.parametrize("cls", [DormandPrince54, RungeKutta4])
def test_same_crossing_is_not_triggered_twice(action: Action, cls: Any) -> None:
    # The reset leaves the state unchanged, so g is still at its post-crossing value.
    kwargs: dict[str, Any] = {"action": action}
    if action is Action.RESET_STATE:
        kwargs["reset"] = lambda t, y: y
    ev = Event(function=lambda t, y: y[0] - 0.5, **kwargs)
    solver = cls(0.1) if cls is RungeKutta4 else cls()
    res = solver.solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])
    assert len(res.events) == 1
    assert res.t == 1.0
    assert res.y[0] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.req("4.5")
def test_reset_restarts_with_a_fresh_rhs_evaluation_at_the_event() -> None:
    calls: list[float] = []

    def rhs(t: float, y: Vec) -> Vec:
        calls.append(t)
        return np.ones_like(y)

    ev = Event(function=lambda t, y: y[0] - 0.5, action=Action.RESET_DERIVATIVES)
    res = RungeKutta4(0.3).solve(rhs, (0.0, 1.0), np.array([0.0]), events=[ev])
    [rec] = res.events
    assert rec.t in calls
    assert rec.y_after[0] == rec.y_before[0]
    assert res.n_evaluations == len(calls)
    assert res.y[0] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.req("4.5")
def test_bouncing_ball_bounces_once_per_impact() -> None:
    e, h0, v0 = 0.5, 10.0, 1.0
    v_impact = math.sqrt(v0 * v0 + 2.0 * G * h0)
    expected = [(v0 + v_impact) / G]
    for k in range(1, 5):
        expected.append(expected[-1] + 2.0 * e**k * v_impact / G)
    res = DormandPrince853().solve(
        ball, (0.0, expected[-1] + 0.05), np.array([h0, v0]), events=[bounce(e)]
    )
    assert len(res.events) == len(expected)
    for rec, t_exp in zip(res.events, expected, strict=True):
        assert rec.t == pytest.approx(t_exp, abs=1e-6)
        assert rec.y_after[1] > 0.0


def test_reset_output_shape_is_checked() -> None:
    ev = Event(
        function=lambda t, y: y[0] - 0.5,
        action=Action.RESET_STATE,
        reset=lambda t, y: np.array([0.0, 0.0]),
    )
    with pytest.raises(DimensionError):
        DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])


def test_reset_must_be_finite() -> None:
    ev = Event(
        function=lambda t, y: y[0] - 0.5,
        action=Action.RESET_STATE,
        reset=lambda t, y: np.array([np.nan]),
    )
    with pytest.raises(ValueError, match="not finite"):
        DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])


def test_continue_before_reset_is_recorded_then_reset_cuts_the_step() -> None:
    early = Event(function=lambda t, y: y[0] - 0.2, name="early")
    reset = Event(
        function=lambda t, y: y[0] - 0.5,
        action=Action.RESET_STATE,
        reset=lambda t, y: y + 10.0,
        name="reset",
    )
    late = Event(function=lambda t, y: y[0] - 0.8, name="late")
    res = DormandPrince853().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[late, early, reset])
    # `late` is never seen: the state jumps from 0.5 to 10.5 before reaching 0.8.
    # Ends at 10.5 + (1 - 0.5) = 11.
    assert [r.event.name for r in res.events] == ["early", "reset"]
    assert res.y[0] == pytest.approx(11.0, abs=1e-8)


# --- dense output across events ----------------------------------------------------------


@pytest.mark.req("5.4")
@pytest.mark.parametrize("cls", [DormandPrince54, DormandPrince853])
def test_dense_side_at_a_state_reset(cls: Any) -> None:
    ev = Event(
        function=lambda t, y: y[0] - 0.5,
        direction="increasing",
        action=Action.RESET_STATE,
        reset=lambda t, y: y - 1.0,
    )
    res = cls().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev], dense=True)
    assert res.sol is not None
    [rec] = res.events
    assert res.sol(rec.t)[0] == pytest.approx(rec.y_after[0], abs=1e-12)
    assert res.sol(rec.t, side="after")[0] == pytest.approx(rec.y_after[0], abs=1e-12)
    assert res.sol(rec.t, side="before")[0] == pytest.approx(rec.y_before[0], abs=1e-12)
    # Away from the reset, each side follows its own branch.
    assert res.sol(0.25)[0] == pytest.approx(0.25, abs=1e-10)
    assert res.sol(0.75)[0] == pytest.approx(-0.25, abs=1e-8)
    both = res.sol(np.array([0.25, rec.t, 0.75]), side="before")
    assert both[:, 0] == pytest.approx([0.25, rec.y_before[0], -0.25], abs=1e-8)


@pytest.mark.req("5.4")
def test_dense_side_at_a_state_reset_backward() -> None:
    ev = Event(
        function=lambda t, y: y[0] - 0.5,
        direction="decreasing",
        action=Action.RESET_STATE,
        reset=lambda t, y: y + 1.0,
    )
    res = DormandPrince853().solve(ramp, (1.0, 0.0), np.array([1.0]), events=[ev], dense=True)
    assert res.sol is not None
    [rec] = res.events
    # Backward, "after" is the later one in the direction of integration: smaller time.
    assert res.sol(rec.t)[0] == pytest.approx(rec.y_after[0], abs=1e-12)
    assert res.sol(rec.t, side="before")[0] == pytest.approx(rec.y_before[0], abs=1e-12)
    assert res.sol(0.75)[0] == pytest.approx(0.75, abs=1e-8)
    assert res.sol(0.25)[0] == pytest.approx(1.25, abs=1e-8)


@pytest.mark.req("5.4")
def test_dense_segment_cut_by_event_keeps_its_polynomial() -> None:
    # One big step over the whole span: the cut must not change the values before the event.
    ev = Event(
        function=lambda t, y: y[0] - 0.5,
        action=Action.RESET_STATE,
        reset=lambda t, y: y * 0.0,
    )
    res = RungeKutta4(1.0).solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev], dense=True)
    assert res.sol is not None
    assert res.sol(0.4)[0] == pytest.approx(0.4, abs=1e-12)
    assert res.sol(0.6)[0] == pytest.approx(0.1, abs=1e-8)


@pytest.mark.req("5.4")
def test_dense_bouncing_ball_is_continuous_between_bounces() -> None:
    e = 0.5
    res = DormandPrince853().solve(
        ball, (0.0, 5.0), np.array([10.0, 1.0]), events=[bounce(e)], dense=True
    )
    assert res.sol is not None
    assert len(res.events) >= 2
    first, second = res.events[0], res.events[1]
    mid = 0.5 * (first.t + second.t)
    tau = mid - first.t
    v_after = e * math.sqrt(1.0 + 2.0 * G * 10.0)
    assert res.sol(mid)[0] == pytest.approx(v_after * tau - 0.5 * G * tau**2, abs=1e-6)
    assert res.sol(first.t, side="before")[1] == pytest.approx(first.y_before[1], abs=1e-12)
    assert res.sol(first.t)[1] == pytest.approx(v_after, abs=1e-6)
