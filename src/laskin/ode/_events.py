"""Event definitions for the ODE solvers.

Holds the public :class:`Action`, :class:`Event` and :class:`EventRecord` types and the
:class:`EventDetector`, which finds and orders zero crossings of the event functions on the
interpolant of an accepted step. Acting on the events is the solver's job.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from laskin.diff import Gradient, Hessian
from laskin.roots import bracketing_brent

__all__ = ["Action", "Crossing", "Event", "EventDetector", "EventRecord"]

Array = NDArray[Any]


class Action(Enum):
    """What the solver does when an event fires."""

    CONTINUE = "continue"
    STOP = "stop"
    RESET_STATE = "reset_state"
    RESET_DERIVATIVES = "reset_derivatives"


@dataclass(frozen=True)
class Event:
    """A zero crossing of ``function(t, y)`` that the solver locates and acts on.

    Args:
        function: The event function ``g(t, y)``; an event occurs where it changes sign.
        action: What to do at the event.
        direction: Which sign change counts, relative to the direction of integration.
        reset: New state ``reset(t, y)``. Required for ``RESET_STATE``, forbidden otherwise.
        max_check: Largest spacing in seconds between samples of ``g`` inside a step.
        time_tolerance: Event time tolerance in seconds.
        name: Optional label.

    Raises:
        ValueError: If ``reset`` is missing for ``RESET_STATE`` or given for another action.
    """

    function: Callable[[float, Array], Any]
    action: Action = Action.CONTINUE
    direction: Literal["any", "increasing", "decreasing"] = "any"
    reset: Callable[[float, Array], Array] | None = None
    max_check: float = np.inf
    time_tolerance: float = 1e-9
    name: str = ""

    def __post_init__(self) -> None:
        if self.action is Action.RESET_STATE:
            if self.reset is None:
                raise ValueError("reset is required when action is Action.RESET_STATE")
        elif self.reset is not None:
            raise ValueError(f"reset is only allowed with Action.RESET_STATE, not {self.action}")


@dataclass(frozen=True, slots=True)
class EventRecord:
    """One event that occurred during a run.

    Args:
        event: The event that fired.
        t: Event time.
        y_before: State just before the action.
        y_after: State just after the action.
        t_derivative: Derivatives of ``t`` with respect to the seeded variables, shape
            ``(n,)``, in a run with a ``Gradient`` state. ``None`` otherwise. In such a run
            ``y_before`` and ``y_after`` are ``Gradient`` states at the moving event time
            (their derivatives include the change of ``t``).
    """

    event: Event
    t: float
    y_before: Array
    y_after: Array
    t_derivative: Array | None = None


@dataclass(frozen=True, slots=True)
class Crossing:
    """A located zero crossing.

    Attributes:
        index: Position of the event in the registration order.
        t: Event time: the end of the final bracket after the crossing, in the direction of
            integration.
        sign: Sign of the event function just past the crossing (``+1`` or ``-1``).
        t_before: The other end of the final bracket, on the side before the crossing. It
            differs from ``t`` by at most the time tolerance.
    """

    index: int
    t: float
    sign: int
    t_before: float


def _scalar(x: Any) -> float:
    """Value of an event function result, which may be a derivative type."""
    return float(x.value if isinstance(x, Gradient | Hessian) else x)


def _sign(value: float) -> int:
    return (value > 0.0) - (value < 0.0)


class EventDetector:
    """Finds crossings of event functions, in time order, on the interpolant of each step.

    For each event it remembers the sign of ``g`` at the last sample (``prev``), the time of
    the last non-zero sample (``anchor``) and, if ``g`` is currently exactly zero after a
    non-zero sample, the time where it became zero (``zero_t``). ``expected`` holds the sign
    that ``g`` must show after a restart before the event is armed again.

    Args:
        events: The events, in registration order.
        t: Start time of the run.
        y: State at ``t``.

    Raises:
        ValueError: If an event has a non-positive ``max_check`` or ``time_tolerance``, or
            ``g`` is not finite.
    """

    def __init__(self, events: Sequence[Event], t: float, y: Array) -> None:
        for ev in events:
            if not ev.max_check > 0.0:
                raise ValueError("Event.max_check must be positive")
            if not ev.time_tolerance > 0.0:
                raise ValueError("Event.time_tolerance must be positive")
        self._events = tuple(events)
        n = len(self._events)
        self._prev = [0] * n
        self._anchor = [t] * n
        self._zero_t: list[float | None] = [None] * n
        self._expected = [0] * n
        for i in range(n):
            self._observe(i, t, self._sample(i, t, y))

    @property
    def events(self) -> tuple[Event, ...]:
        """The events, in registration order."""
        return self._events

    def snapshot(self) -> tuple[list[int], list[float], list[float | None], list[int]]:
        """Copy of the sign memory, for :meth:`restore`."""
        return (
            list(self._prev),
            list(self._anchor),
            list(self._zero_t),
            list(self._expected),
        )

    def restore(self, saved: tuple[list[int], list[float], list[float | None], list[int]]) -> None:
        """Return to a state taken with :meth:`snapshot`."""
        self._prev, self._anchor, self._zero_t, self._expected = (
            list(saved[0]),
            list(saved[1]),
            list(saved[2]),
            list(saved[3]),
        )

    def _sample(self, i: int, t: float, y: Array) -> int:
        value = _scalar(self._events[i].function(t, y))
        if not np.isfinite(value):
            raise ValueError(f"event function {i} is not finite at t={t!r}")
        return _sign(value)

    def _wanted(self, i: int, new_sign: int) -> bool:
        direction = self._events[i].direction
        return direction == "any" or (direction == "increasing") == (new_sign > 0)

    def _observe(self, i: int, t: float, s: int) -> tuple[float, float] | None:
        """Take a sample. Returns the bracket of a wanted crossing, else ``None``."""
        if s == 0:
            if self._prev[i] != 0 and self._zero_t[i] is None:
                self._zero_t[i] = t
            return None
        prev, anchor, zero_t = self._prev[i], self._anchor[i], self._zero_t[i]
        self._prev[i], self._anchor[i], self._zero_t[i] = s, t, None
        if self._expected[i] != 0:
            if s == self._expected[i]:
                self._expected[i] = 0
            return None
        if prev == 0 or prev == s or not self._wanted(i, s):
            return None
        return (anchor if zero_t is None else zero_t, t)

    def scan(self, t_a: float, t_b: float, state_at: Callable[[float], Array]) -> list[Crossing]:
        """Crossings inside the step from ``t_a`` to ``t_b``, in the order they are handled.

        Each ``g`` is sampled at most ``max_check`` apart, in the direction of integration.
        Crossings are ordered by time in that direction, and those within tolerance of each
        other by registration order. The sign memory moves to ``t_b`` as if every crossing
        had been processed without a restart.

        Args:
            t_a: Start of the step.
            t_b: End of the step (earlier than ``t_a`` when integrating backward).
            state_at: State on the step's interpolant. It must return the exact states at
                ``t_a`` and ``t_b``.
        """
        direction = 1.0 if t_b >= t_a else -1.0
        found: list[Crossing] = []
        for i, ev in enumerate(self._events):
            span = abs(t_b - t_a)
            n = 1 if not np.isfinite(ev.max_check) else max(1, int(np.ceil(span / ev.max_check)))
            times = np.linspace(t_a, t_b, n + 1)
            times[0], times[-1] = t_a, t_b
            for t in times:
                tf = float(t)
                y = state_at(tf)
                bracket = self._observe(i, tf, self._sample(i, tf, y))
                if bracket is None:
                    continue
                t_event, t_before = self._locate(i, bracket, state_at, direction)
                s = self._prev[i]
                found.append(Crossing(i, t_event, s, t_before))
                # Continue after the crossing from the bracket end, where g has sign s.
                self._anchor[i] = t_event
        return self._order(found, direction)

    def _locate(
        self,
        i: int,
        bracket: tuple[float, float],
        state_at: Callable[[float], Array],
        direction: float,
    ) -> tuple[float, float]:
        ev = self._events[i]

        def g(t: float) -> float:
            return _scalar(ev.function(t, state_at(t)))

        root = bracketing_brent(g, bracket[0], bracket[1], xtol=ev.time_tolerance)
        lo, hi = root.bracket if root.bracket is not None else (root.x, root.x)
        return (hi, lo) if direction > 0.0 else (lo, hi)

    def _order(self, found: list[Crossing], direction: float) -> list[Crossing]:
        """Sort by time in the direction of integration; ties within tolerance by index."""
        by_time = sorted(found, key=lambda c: (direction * c.t, c.index))
        out: list[Crossing] = []
        rest = by_time
        while rest:
            head = rest[0]
            tol = self._events[head.index].time_tolerance
            group = [c for c in rest if direction * (c.t - head.t) <= tol]
            group.sort(key=lambda c: (c.index, direction * c.t))
            out.extend(group)
            rest = [c for c in rest if c not in group]
        return out

    def restart(self, t: float, y: Array, crossed: Sequence[Crossing] = ()) -> None:
        """Re-seed the sign memory at a restart from state ``y`` at time ``t``.

        An event in ``crossed`` is ignored until ``g`` shows the sign it had just past its
        crossing, so the crossing is not found again. If ``g`` is exactly zero at the restart,
        its first non-zero sample is taken as the starting sign instead. Other events take
        their starting sign from the new state, so a jump in ``g`` caused by a reset is not an
        event.
        """
        expected = {c.index: c.sign for c in crossed}
        for i in range(len(self._events)):
            self._prev[i], self._anchor[i], self._zero_t[i] = 0, t, None
            self._expected[i] = expected.get(i, 0)
            s = self._sample(i, t, y)
            if s == 0:
                # g is exactly zero: its first non-zero sample is the starting sign, so
                # nothing can be re-found and nothing needs to be waited for.
                self._expected[i] = 0
            self._observe(i, t, s)
