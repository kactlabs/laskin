"""Step kernel shared by every explicit Runge-Kutta method.

This module takes only arrays, scalars and callables, so it can be replaced by compiled code
without changing the public classes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = ["StepOutput", "rk_step"]


class StepOutput(NamedTuple):
    """Result of one Runge-Kutta step.

    ``k`` holds every stage derivative, including the FSAL one. ``f_new`` is the derivative at
    the new point for FSAL methods, else ``None``. ``err`` and ``err3`` are the local error
    estimates ``h * sum(e * k)`` and ``h * sum(e3 * k)``, or ``None`` if the weights are absent.
    """

    y_new: Any
    f_new: Any
    k: list[Any]
    err: Any
    err3: Any


def _combine(weights: Sequence[float], k: Sequence[Any]) -> Any:
    """Weighted sum of stage derivatives, skipping zero weights."""
    total = None
    for w, ki in zip(weights, k, strict=False):
        if w == 0.0:
            continue
        term = w * ki
        total = term if total is None else total + term
    if total is None:
        return 0.0 * k[0]
    return total


@lru_cache(maxsize=256)
def _weights(row: tuple[float, ...]) -> NDArray[np.float64]:
    """Column vector of weights for the stacked-array path."""
    return np.asarray(row, dtype=np.float64).reshape(-1, 1)


def _combine_rows(row: tuple[float, ...], stages: NDArray[np.float64]) -> NDArray[np.float64]:
    """``sum(w_i * stages[i])`` for plain arrays, in the same order as :func:`_combine`.

    One multiplication and one reduction over the leading axis (which adds the rows one after
    another) replace a Python loop of temporaries, so the result is bit-for-bit the same. The
    zero weights add exact zeros.
    """
    m = len(row)
    total: NDArray[np.float64] = np.add.reduce(_weights(row) * stages[:m], axis=0)
    return total


def rk_step(
    rhs: Callable[[float, Any], Any],
    t: float,
    y: Any,
    h: float,
    f0: Any,
    a: Sequence[Sequence[float]],
    b: Sequence[float],
    c: Sequence[float],
    e: Sequence[float] | None = None,
    e3: Sequence[float] | None = None,
    fsal: bool = False,
) -> StepOutput:
    """Advance ``y' = rhs(t, y)`` by one step ``h`` with an explicit Runge-Kutta tableau.

    ``f0`` is ``rhs(t, y)``, supplied by the caller so that FSAL methods can reuse it. With
    ``fsal`` true, one extra evaluation at ``(t + h, y_new)`` is appended to the stages and
    returned as ``f_new``; ``e`` and ``e3`` then have ``len(b) + 1`` entries.
    """
    if type(y) is np.ndarray and type(f0) is np.ndarray:
        return _rk_step_array(rhs, t, y, h, f0, a, b, c, e, e3, fsal)
    k: list[Any] = [f0]
    for i, row in enumerate(a):
        y_stage = y + h * _combine(row, k)
        k.append(rhs(t + c[i + 1] * h, y_stage))
    y_new = y + h * _combine(b, k)
    f_new = None
    if fsal:
        f_new = rhs(t + h, y_new)
        k.append(f_new)
    err = None if e is None else h * _combine(e, k)
    err3 = None if e3 is None else h * _combine(e3, k)
    return StepOutput(y_new, f_new, k, err, err3)


def _rk_step_array(
    rhs: Callable[[float, Any], Any],
    t: float,
    y: NDArray[np.float64],
    h: float,
    f0: NDArray[np.float64],
    a: Sequence[Sequence[float]],
    b: Sequence[float],
    c: Sequence[float],
    e: Sequence[float] | None,
    e3: Sequence[float] | None,
    fsal: bool,
) -> StepOutput:
    """:func:`rk_step` for plain arrays, with the stage derivatives stacked in one buffer."""
    stages = np.empty((len(a) + 1 + int(fsal), f0.size), dtype=np.float64)
    stages[0] = f0
    for i, row in enumerate(a):
        y_stage = y + h * _combine_rows(tuple(row), stages)
        stages[i + 1] = rhs(t + c[i + 1] * h, y_stage)
    y_new = y + h * _combine_rows(tuple(b), stages)
    f_new = None
    if fsal:
        f_new = rhs(t + h, y_new)
        stages[-1] = f_new
    err = None if e is None else h * _combine_rows(tuple(e), stages)
    err3 = None if e3 is None else h * _combine_rows(tuple(e3), stages)
    return StepOutput(y_new, f_new, list(stages), err, err3)
