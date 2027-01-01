"""Unit tests for event detection and ordering (task 8.2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.ode import (
    DormandPrince54,
    DormandPrince853,
    Event,
    RungeKutta4,
)
from laskin.ode._events import EventDetector

Vec = NDArray[np.float64]


def ramp(t: float, y: Vec) -> Vec:
    """y' = 1, so y = y0 + t."""
    return np.ones_like(y)


def oscillator(t: float, y: Vec) -> Vec:
    return np.array([y[1], -y[0]])


def times(result: Any) -> list[float]:
    return [r.t for r in result.events]


def names(result: Any) -> list[str]:
    return [r.event.name for r in result.events]


# --- 4.1 location ------------------------------------------------------------------------


@pytest.mark.req("4.1")
@pytest.mark.parametrize("tol", [1e-9, 1e-6])
def test_crossing_located_within_tolerance_and_after_crossing(tol: float) -> None:
    ev = Event(function=lambda t, y: y[0], time_tolerance=tol)
    res = DormandPrince853().solve(
        oscillator, (0.5, 3.0), np.array([math.cos(0.5), 0.0]), events=[ev]
    )
    # y = cos(0.5) cos(t - 0.5) has its zero at 0.5 + pi/2.
    [rec] = res.events
    assert 0.0 <= rec.t - (0.5 + math.pi / 2) <= tol * 1.0000001
    assert rec.y_before[0] == pytest.approx(0.0, abs=1e-6)
    assert rec.y_after[0] == rec.y_before[0]


@pytest.mark.req("4.1")
def test_event_time_is_bracket_end_after_crossing_backward() -> None:
    ev = Event(function=lambda t, y: y[0] - 0.5, time_tolerance=1e-6)
    res = RungeKutta4(0.25).solve(ramp, (1.0, 0.0), np.array([1.0]), events=[ev])
    [rec] = res.events
    # y = 1 - (1 - t)... y = t here; backward the "after" end is the smaller time.
    assert 0.5 - 1e-6 * 1.0000001 <= rec.t <= 0.5


@pytest.mark.req("4.1")
def test_no_crossing_no_events() -> None:
    ev = Event(function=lambda t, y: y[0] + 10.0)
    res = DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])
    assert res.events == ()


# --- direction ---------------------------------------------------------------------------


@pytest.mark.req("4.1")
@pytest.mark.parametrize(("direction", "count"), [("any", 3), ("increasing", 1), ("decreasing", 2)])
def test_direction_filter_forward(direction: Any, count: int) -> None:
    # g = sin(y), y from 0.5 to 3 pi + 1: zeros at pi (down), 2 pi (up) and 3 pi (down).
    ev = Event(function=lambda t, y: math.sin(y[0]), direction=direction, max_check=0.1)
    res = RungeKutta4(1.0).solve(ramp, (0.0, 3 * math.pi + 0.5), np.array([0.5]), events=[ev])
    assert len(res.events) == count


@pytest.mark.req("4.1")
def test_direction_is_relative_to_integration_direction() -> None:
    # Backward, y = t decreases, so g = y - 0.5 goes from positive to negative: "decreasing".
    dec = Event(function=lambda t, y: y[0] - 0.5, direction="decreasing")
    inc = Event(function=lambda t, y: y[0] - 0.5, direction="increasing")
    solver = RungeKutta4(0.3)
    assert len(solver.solve(ramp, (1.0, 0.0), np.array([1.0]), events=[dec]).events) == 1
    assert solver.solve(ramp, (1.0, 0.0), np.array([1.0]), events=[inc]).events == ()
    assert len(solver.solve(ramp, (0.0, 1.0), np.array([0.0]), events=[inc]).events) == 1
    assert solver.solve(ramp, (0.0, 1.0), np.array([0.0]), events=[dec]).events == ()


# --- 4.2 max_check -----------------------------------------------------------------------


def _multi_crossing(max_check: float) -> int:
    ev = Event(function=lambda t, y: math.sin(3.0 * y[0]), max_check=max_check)
    res = RungeKutta4(4.0).solve(ramp, (0.0, 8.1), np.array([0.1]), events=[ev])
    return len(res.events)


@pytest.mark.req("4.2")
def test_max_check_finds_several_crossings_in_one_step() -> None:
    # y = 0.1 + t, so g crosses zero at 3 y = k pi for k = 1..7 inside y in (0.1, 8.2).
    assert _multi_crossing(0.2) == 7
    assert _multi_crossing(np.inf) < 7


@pytest.mark.req("4.2")
def test_max_check_times_match_analytic() -> None:
    ev = Event(function=lambda t, y: math.sin(3.0 * y[0]), max_check=0.2, time_tolerance=1e-10)
    res = RungeKutta4(4.0).solve(ramp, (0.0, 8.1), np.array([0.1]), events=[ev])
    expected = [k * math.pi / 3.0 - 0.1 for k in range(1, 8) if k * math.pi / 3.0 - 0.1 <= 8.1]
    assert times(res) == pytest.approx(expected, abs=2e-10)


# --- 4.3 ordering ------------------------------------------------------------------------


def _two_events() -> list[Event]:
    return [
        Event(function=lambda t, y: y[0] - 0.7, name="late"),
        Event(function=lambda t, y: y[0] - 0.3, name="early"),
    ]


@pytest.mark.req("4.3")
def test_events_in_one_step_are_in_time_order_forward() -> None:
    res = RungeKutta4(1.0).solve(ramp, (0.0, 1.0), np.array([0.0]), events=_two_events())
    assert names(res) == ["early", "late"]
    assert times(res) == sorted(times(res))


@pytest.mark.req("4.3")
def test_events_in_one_step_are_in_time_order_backward() -> None:
    res = RungeKutta4(1.0).solve(ramp, (1.0, 0.0), np.array([1.0]), events=_two_events())
    assert names(res) == ["late", "early"]
    assert times(res) == sorted(times(res), reverse=True)


# --- 4.4 simultaneous --------------------------------------------------------------------


@pytest.mark.req("4.4")
def test_simultaneous_events_use_registration_order() -> None:
    evs = [
        Event(function=lambda t, y: y[0] - 0.5, name="b"),
        Event(function=lambda t, y: y[0] - 0.5, name="a"),
        Event(function=lambda t, y: y[0] - 0.5, name="c"),
    ]
    res = RungeKutta4(1.0).solve(ramp, (0.0, 1.0), np.array([0.0]), events=evs)
    assert names(res) == ["b", "a", "c"]


@pytest.mark.req("4.4")
def test_events_within_tolerance_use_registration_order_not_time() -> None:
    evs = [
        Event(function=lambda t, y: y[0] - 0.5 - 2e-7, time_tolerance=1e-6, name="first"),
        Event(function=lambda t, y: y[0] - 0.5, time_tolerance=1e-6, name="second"),
    ]
    res = RungeKutta4(1.0).solve(ramp, (0.0, 1.0), np.array([0.0]), events=evs)
    assert names(res) == ["first", "second"]


@pytest.mark.req("4.4")
def test_events_further_apart_than_tolerance_use_time_order() -> None:
    evs = [
        Event(function=lambda t, y: y[0] - 0.5 - 1e-3, time_tolerance=1e-6, name="first"),
        Event(function=lambda t, y: y[0] - 0.5, time_tolerance=1e-6, name="second"),
    ]
    res = RungeKutta4(1.0).solve(ramp, (0.0, 1.0), np.array([0.0]), events=evs)
    assert names(res) == ["second", "first"]


# --- 4.6 zero at the start ---------------------------------------------------------------


@pytest.mark.req("4.6")
def test_zero_at_start_is_not_reported() -> None:
    ev = Event(function=lambda t, y: y[0])
    res = RungeKutta4(0.25).solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])
    assert res.events == ()


@pytest.mark.req("4.6")
def test_zero_at_start_later_crossings_are_detected() -> None:
    ev = Event(function=lambda t, y: y[0], time_tolerance=1e-10)
    res = DormandPrince853(rtol=1e-12, atol=1e-12).solve(
        oscillator, (0.0, 7.0), np.array([0.0, 1.0]), events=[ev]
    )
    assert times(res) == pytest.approx([math.pi, 2 * math.pi], abs=2e-10)


@pytest.mark.req("4.6")
def test_zero_at_start_backward() -> None:
    ev = Event(function=lambda t, y: y[0], time_tolerance=1e-10)
    res = DormandPrince853(rtol=1e-12, atol=1e-12).solve(
        oscillator, (0.0, -4.0), np.array([0.0, 1.0]), events=[ev]
    )
    assert times(res) == pytest.approx([-math.pi], abs=2e-10)


# --- sign memory -------------------------------------------------------------------------


def _detector(y0: float) -> EventDetector:
    return EventDetector([Event(function=lambda t, y: y[0])], 0.0, np.array([y0]))


@pytest.mark.req("4.1")
def test_restart_sign_memory_suppresses_repeat_crossing() -> None:
    det = _detector(-0.5)
    [c] = det.scan(0.0, 1.0, lambda t: np.array([t - 0.5]))
    assert c.sign == 1
    assert c.t == pytest.approx(0.5, abs=1e-8)

    # Restart just after the crossing, with g still showing the old sign.
    def shifted(t: float) -> Vec:
        return np.array([t - 0.5 - 0.001])

    det.restart(0.5, shifted(0.5), [c])
    assert det.scan(0.5, 1.0, shifted) == []
    # Memory is cleared once the expected sign was seen: a later downward crossing is found.
    [d] = det.scan(1.0, 2.0, lambda t: np.array([0.499 - (t - 1.0)]))
    assert d.sign == -1
    assert d.t == pytest.approx(1.499, abs=1e-8)


@pytest.mark.req("4.1")
def test_restart_without_memory_finds_the_crossing_again() -> None:
    det = _detector(-0.5)
    [c] = det.scan(0.0, 1.0, lambda t: np.array([t - 0.5]))

    def shifted(t: float) -> Vec:
        return np.array([t - 0.5 - 0.001])

    det.restart(0.5, shifted(0.5), [])
    [again] = det.scan(0.5, 1.0, shifted)
    assert again.t > c.t


@pytest.mark.req("4.6")
def test_restart_with_zero_uses_first_nonzero_sample() -> None:
    det = _detector(1.0)
    det.restart(0.0, np.array([0.0]))
    assert det.scan(0.0, 1.0, lambda t: np.array([t])) == []
    [c] = det.scan(1.0, 3.0, lambda t: np.array([2.0 - t]))
    assert c.sign == -1


@pytest.mark.req("4.6")
def test_zero_sample_at_step_end_then_crossing_is_found() -> None:
    det = _detector(-1.0)
    assert det.scan(0.0, 1.0, lambda t: np.array([t - 1.0])) == []
    [c] = det.scan(1.0, 2.0, lambda t: np.array([t - 1.0]))
    assert c.t == pytest.approx(1.0, abs=1e-8)


# --- input checks ------------------------------------------------------------------------


def test_non_event_is_rejected() -> None:
    with pytest.raises(TypeError, match="Event"):
        DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[object()])  # type: ignore[list-item]


@pytest.mark.parametrize("field", ["max_check", "time_tolerance"])
def test_non_positive_event_settings_are_rejected(field: str) -> None:
    ev = Event(
        function=lambda t, y: y[0],
        max_check=0.0 if field == "max_check" else 1.0,
        time_tolerance=0.0 if field == "time_tolerance" else 1e-9,
    )
    with pytest.raises(ValueError, match=field):
        DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])


def test_non_finite_event_function_is_rejected() -> None:
    ev = Event(function=lambda t, y: float("nan"))
    with pytest.raises(ValueError, match="finite"):
        DormandPrince54().solve(ramp, (0.0, 1.0), np.array([0.0]), events=[ev])


def test_events_do_not_change_trajectory_or_dense_output() -> None:
    ev = Event(function=lambda t, y: y[0] - 0.3)
    plain = DormandPrince853().solve(oscillator, (0.0, 2.0), np.array([1.0, 0.0]), dense=True)
    with_ev = DormandPrince853().solve(
        oscillator, (0.0, 2.0), np.array([1.0, 0.0]), dense=True, events=[ev]
    )
    assert np.array_equal(plain.y, with_ev.y)
    assert plain.sol is not None and with_ev.sol is not None
    assert np.array_equal(plain.sol(1.234), with_ev.sol(1.234))
    assert len(with_ev.events) == 1
