"""Bouncing-ball tests: impact time and derivatives through a bounce (task 8.5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, variables
from laskin.ode import Action, DormandPrince853, Event

Vec = NDArray[np.float64]

G = 9.80665
START = np.array([10.0, 1.0])  # height in m, upward speed in m/s
RETENTION = 0.8
T_END = 2.0
IMPACT_TIME = 1.5336945825

EXPECTED_JACOBIAN = np.array([[-0.21374849, -0.70086923], [1.25722647, 1.12820142]])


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


def solver() -> DormandPrince853:
    return DormandPrince853(rtol=1e-12, atol=1e-13)


def analytic_state(p: Vec) -> Vec:
    """Closed-form (height, velocity) at ``T_END`` after one bounce."""
    h0, v0 = float(p[0]), float(p[1])
    t_hit = (v0 + math.sqrt(v0 * v0 + 2.0 * G * h0)) / G
    v_after = -RETENTION * (v0 - G * t_hit)
    tau = T_END - t_hit
    return np.array([v_after * tau - 0.5 * G * tau * tau, v_after - G * tau])


@pytest.mark.req("18.3")
def test_impact_time_of_ball_dropped_from_10_m() -> None:
    res = solver().solve(fall, (0.0, 5.0), START, events=[ground(Action.STOP)])
    assert res.status == "stopped_by_event"
    assert len(res.events) == 1
    assert abs(res.events[0].t - IMPACT_TIME) < 1e-9
    assert abs(res.t - IMPACT_TIME) < 1e-9


@pytest.mark.req("18.3")
def test_impact_time_matches_the_closed_form() -> None:
    closed = (START[1] + math.sqrt(START[1] ** 2 + 2.0 * G * START[0])) / G
    assert abs(closed - IMPACT_TIME) < 1e-9


@pytest.mark.req("18.4")
def test_derivatives_through_the_bounce_match_the_specified_values() -> None:
    res = solver().solve(fall, (0.0, T_END), variables(START), events=[ground(Action.RESET_STATE)])
    assert isinstance(res.y, Gradient)
    assert len(res.events) == 1
    np.testing.assert_allclose(res.y.deriv, EXPECTED_JACOBIAN, rtol=0.0, atol=1e-7)


@pytest.mark.req("18.4")
def test_specified_values_agree_with_the_closed_form() -> None:
    """Independent check of the spec numbers: central differences of the closed form."""
    step = 1e-6
    cols = []
    for i in range(2):
        d = np.zeros(2)
        d[i] = step
        cols.append((analytic_state(START + d) - analytic_state(START - d)) / (2.0 * step))
    np.testing.assert_allclose(np.stack(cols, axis=-1), EXPECTED_JACOBIAN, rtol=0.0, atol=1e-7)
