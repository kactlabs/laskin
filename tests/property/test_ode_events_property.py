"""Properties 6 and 7 for ODE events.
**Property 6: Every well-separated event is found once.**
**Property 7: Derivatives through resets match differences.**
**Validates: Requirements 4.1, 4.2, 4.3, 4.5, 4.7**

Property 6: for ``y = sin(w t + phi)`` (solved as a rotation) and the event function
``y - c``, whose crossings are all further apart than ``max_check``, the events found over a
span have exactly the analytic count and times, forward and backward. Times agree to
``_TIME_ATOL``. Crossings closer than ``_EDGE`` to either end of the span are excluded by the
generator, because a crossing at the end is not decided by the analytic answer.

Property 7: a ball with height ``h0`` in [1, 20], upward speed ``v0`` in [-5, 5] and bounce
factor ``e`` in [0.3, 0.9] is integrated from a ``Gradient`` start through one bounce. The end
time lies between the first and second impact, at least 20 % of the gap from either, so
impacts are never grazing. The Jacobian of the final state with respect to ``(h0, v0)`` must
match central differences of the closed form.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, variables
from laskin.ode import Action, DormandPrince853, Event

Vec = NDArray[np.float64]
_SETTINGS = settings(max_examples=100, deadline=None)
_TIME_ATOL = 1e-7
_EDGE = 1e-3
_DIFF_STEP = 1e-5
_JAC_ATOL = 1e-7
_JAC_RTOL = 1e-7
G = 9.80665


def _finite(lo: float, hi: float) -> st.SearchStrategy[float]:
    return st.floats(min_value=lo, max_value=hi, allow_nan=False, allow_infinity=False)


# --- Property 6 --------------------------------------------------------------------------


def _analytic_crossings(
    w: float, phi: float, c: float, t0: float, t1: float, margin: float = 0.0
) -> list[float]:
    """Sorted times in ``(t0, t1)`` where ``sin(w t + phi) = c``.

    A positive ``margin`` widens the window on both sides, so crossings that sit on or just
    outside an end of the span are returned too.
    """
    a = math.asin(c)
    lo, hi = min(t0, t1) - margin, max(t0, t1) + margin
    out: list[float] = []
    k_lo = math.floor((w * lo + phi) / (2.0 * math.pi)) - 1
    k_hi = math.ceil((w * hi + phi) / (2.0 * math.pi)) + 1
    for k in range(k_lo, k_hi + 1):
        for base in (a, math.pi - a):
            t = (base + 2.0 * math.pi * k - phi) / w
            if lo < t < hi:
                out.append(t)
    return sorted(out)


def _rotation(w: float) -> Any:
    def rhs(t: float, y: Vec) -> Vec:
        return np.array([w * y[1], -w * y[0]])

    return rhs


@pytest.mark.req("4.1")
@pytest.mark.req("4.2")
@pytest.mark.req("4.3")
@pytest.mark.req("4.5")
@_SETTINGS
@given(
    w=_finite(1.0, 6.0),
    phi=_finite(0.0, 2.0 * math.pi),
    c=_finite(-0.8, 0.8),
    t0=_finite(-2.0, 2.0),
    length=_finite(1.0, 8.0),
    backward=st.booleans(),
)
def test_property_6_every_well_separated_event_is_found_once(
    w: float, phi: float, c: float, t0: float, length: float, backward: bool
) -> None:
    """**Property 6: Every well-separated event is found once.**

    **Validates: Requirements 4.1, 4.2, 4.3, 4.5, 4.7**
    """
    t1 = t0 + length
    expected = _analytic_crossings(w, phi, c, t0, t1)
    # Keep crossings off the span ends, where the answer is decided by rounding. The window
    # is widened so a crossing exactly at an end (g zero to rounding there) is also excluded.
    near = _analytic_crossings(w, phi, c, t0, t1, margin=_EDGE)
    assume(all(min(abs(t - t0), abs(t - t1)) > _EDGE for t in near))
    a = math.asin(c)
    min_gap = min(math.pi - 2.0 * a, math.pi + 2.0 * a) / w
    event = Event(
        function=lambda t, y: y[0] - c,
        max_check=0.5 * min_gap,
        time_tolerance=1e-9,
    )
    start, end = (t1, t0) if backward else (t0, t1)
    y_start = np.array([math.sin(w * start + phi), math.cos(w * start + phi)])
    res = DormandPrince853(rtol=1e-11, atol=1e-13).solve(
        _rotation(w), (start, end), y_start, events=[event]
    )
    found = [r.t for r in res.events]
    want = sorted(expected, reverse=backward)
    assert len(found) == len(want), (found, want)
    np.testing.assert_allclose(found, want, rtol=0.0, atol=_TIME_ATOL)


# --- Property 7 --------------------------------------------------------------------------


def _fall(t: float, s: Any) -> Any:
    return lk.concat([s[1:2], 0.0 * s[1:2] - G])


def _closed_form(p: Vec, e: float, t_end: float) -> Vec:
    """Height and velocity at ``t_end`` after exactly one bounce."""
    h0, v0 = float(p[0]), float(p[1])
    t_hit = (v0 + math.sqrt(v0 * v0 + 2.0 * G * h0)) / G
    v_after = -e * (v0 - G * t_hit)
    tau = t_end - t_hit
    return np.array([v_after * tau - 0.5 * G * tau * tau, v_after - G * tau])


@pytest.mark.req("4.5")
@pytest.mark.req("4.7")
@_SETTINGS
@given(
    h0=_finite(1.0, 20.0),
    v0=_finite(-5.0, 5.0),
    e=_finite(0.3, 0.9),
    frac=_finite(0.2, 0.8),
)
def test_property_7_derivatives_through_resets_match_differences(
    h0: float, v0: float, e: float, frac: float
) -> None:
    """**Property 7: Derivatives through resets match differences.**

    **Validates: Requirements 4.5, 4.7**
    """
    start = np.array([h0, v0])
    t_hit = (v0 + math.sqrt(v0 * v0 + 2.0 * G * h0)) / G
    v_impact = math.sqrt(v0 * v0 + 2.0 * G * h0)
    gap = 2.0 * e * v_impact / G  # time from the first to the second impact
    t_end = t_hit + frac * gap

    def rebound(t: float, s: Any) -> Any:
        return lk.concat([s[0:1], -e * s[1:2]])

    ground = Event(
        function=lambda t, s: s[0],
        direction="decreasing",
        action=Action.RESET_STATE,
        reset=rebound,
        time_tolerance=1e-13,
    )
    res = DormandPrince853(rtol=1e-12, atol=1e-13).solve(
        _fall, (0.0, t_end), variables(start), events=[ground]
    )
    assert isinstance(res.y, Gradient)
    assert len(res.events) == 1

    cols = []
    for i in range(2):
        d = np.zeros(2)
        d[i] = _DIFF_STEP
        cols.append(
            (_closed_form(start + d, e, t_end) - _closed_form(start - d, e, t_end))
            / (2.0 * _DIFF_STEP)
        )
    expected = np.stack(cols, axis=-1)
    np.testing.assert_allclose(res.y.deriv, expected, rtol=_JAC_RTOL, atol=_JAC_ATOL)
