"""Unit tests for Event, Action and EventRecord (task 8.1)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.ode import Action, Event, EventRecord


def _g(t: float, y: NDArray[Any]) -> float:
    return t


def _r(t: float, y: NDArray[Any]) -> NDArray[Any]:
    return y


@pytest.mark.req("17.4")
def test_action_values() -> None:
    assert {a.name: a.value for a in Action} == {
        "CONTINUE": "continue",
        "STOP": "stop",
        "RESET_STATE": "reset_state",
        "RESET_DERIVATIVES": "reset_derivatives",
    }


@pytest.mark.req("17.4")
def test_event_defaults() -> None:
    ev = Event(function=_g)
    assert ev.action is Action.CONTINUE
    assert ev.direction == "any"
    assert ev.reset is None
    assert ev.max_check == np.inf
    assert ev.time_tolerance == 1e-9
    assert ev.name == ""


@pytest.mark.req("17.4")
def test_event_is_frozen() -> None:
    ev = Event(function=_g)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.name = "x"  # type: ignore[misc]


@pytest.mark.req("17.4")
def test_reset_state_requires_reset() -> None:
    with pytest.raises(ValueError, match="reset"):
        Event(function=_g, action=Action.RESET_STATE)
    ev = Event(function=_g, action=Action.RESET_STATE, reset=_r)
    assert ev.reset is _r


@pytest.mark.req("17.4")
@pytest.mark.parametrize("action", [Action.CONTINUE, Action.STOP, Action.RESET_DERIVATIVES])
def test_reset_forbidden_for_other_actions(action: Action) -> None:
    with pytest.raises(ValueError, match="reset"):
        Event(function=_g, action=action, reset=_r)


@pytest.mark.req("17.4")
def test_event_record_frozen_slotted() -> None:
    ev = Event(function=_g)
    rec = EventRecord(event=ev, t=1.0, y_before=np.zeros(2), y_after=np.ones(2))
    assert rec.event is ev
    assert rec.t == 1.0
    assert not hasattr(rec, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.t = 2.0  # type: ignore[misc]
