"""Bracketed root finding: bisection, Brent, high-order Brent and automatic bracketing.

Every method here keeps a valid bracket ``[lo, hi]`` (``f(lo)`` and ``f(hi)`` have opposite
signs, or one of them is zero) at all times. Interpolation steps are only accepted when they
fall strictly inside the bracket, and a bisection step is forced whenever the bracket has not
at least halved over the last two iterations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from laskin.errors import BracketError, ConvergenceError

__all__ = [
    "RootResult",
    "Side",
    "bisect",
    "bracketing_brent",
    "brent",
    "find_bracket",
]

_EPS = float(np.finfo(float).eps)


class Side(Enum):
    """Which end of the final bracket a bracketed method returns."""

    ANY = "any"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True, slots=True)
class RootResult:
    """Result of a root search.

    Attributes:
        x: The root estimate, chosen according to ``side``.
        f: Function value at ``x``.
        iterations: Number of iterations performed.
        evaluations: Number of function evaluations.
        bracket: Final ``(lower, upper)`` bracket, or ``None`` for open methods.
    """

    x: float
    f: float
    iterations: int
    evaluations: int
    bracket: tuple[float, float] | None


def _evaluate(f: Callable[[float], float], x: float) -> float:
    value = float(f(x))
    if not math.isfinite(value):
        raise ValueError(f"function returned a non-finite value ({value}) at x={x!r}")
    return value


def _pick(side: Side, lo: float, flo: float, hi: float, fhi: float) -> tuple[float, float]:
    if side is Side.LEFT:
        return lo, flo
    if side is Side.RIGHT:
        return hi, fhi
    return (lo, flo) if abs(flo) <= abs(fhi) else (hi, fhi)


def _inverse_interpolate(points: list[tuple[float, float]]) -> float | None:
    """Value at ``y = 0`` of the polynomial ``x(y)`` through ``(x, y)`` points.

    Points with a repeated ``y`` are dropped. Returns ``None`` when fewer than two usable
    points remain or the result is not finite.
    """
    xs: list[float] = []
    ys: list[float] = []
    for x, y in points:
        if y not in ys:
            xs.append(x)
            ys.append(y)
    if len(xs) < 2:
        return None
    # Neville's algorithm evaluated at y = 0.
    p = list(xs)
    n = len(xs)
    for level in range(1, n):
        for i in range(n - level):
            p[i] = (ys[i + level] * p[i] - ys[i] * p[i + 1]) / (ys[i + level] - ys[i])
    result = p[0]
    return result if math.isfinite(result) else None


def _solve(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    order: int,
    xtol: float,
    max_iter: int,
    side: Side,
) -> RootResult:
    """Shared bracketed loop. ``order`` 0 is pure bisection, otherwise inverse interpolation."""
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("bracket ends must be finite")
    if not xtol > 0.0:
        raise ValueError("xtol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    if not isinstance(side, Side):
        raise TypeError("side must be a Side")

    lo, hi = (a, b) if a <= b else (b, a)
    flo = _evaluate(f, lo)
    evaluations = 1
    if flo == 0.0:
        return RootResult(lo, 0.0, 0, evaluations, (lo, lo))
    fhi = _evaluate(f, hi)
    evaluations += 1
    if fhi == 0.0:
        return RootResult(hi, 0.0, 0, evaluations, (hi, hi))
    if (flo < 0.0) == (fhi < 0.0):
        raise BracketError(
            f"interval [{lo!r}, {hi!r}] does not bracket a root: f has the same sign at both ends",
            interval=(lo, hi),
            values=(flo, fhi),
        )

    history: list[tuple[float, float]] = [(lo, flo), (hi, fhi)]
    widths: list[float] = []
    iterations = 0

    def result(lo: float, flo: float, hi: float, fhi: float) -> RootResult:
        x, fx = _pick(side, lo, flo, hi, fhi)
        return RootResult(x, fx, iterations, evaluations, (lo, hi))

    while True:
        tol = xtol + 4.0 * _EPS * max(abs(lo), abs(hi))
        width = hi - lo
        if width <= tol:
            return result(lo, flo, hi, fhi)
        if iterations >= max_iter:
            raise ConvergenceError(
                f"no convergence to xtol={xtol!r} within {max_iter} iterations "
                f"(bracket width {width!r})",
                best_estimate=result(lo, flo, hi, fhi),
                iterations=iterations,
            )

        widths.append(width)
        poor_progress = len(widths) >= 3 and width > 0.5 * widths[-3]
        candidate: float | None = None
        if order > 0 and not poor_progress:
            candidate = _inverse_interpolate(history[-order:])
        delta = 0.5 * tol
        if candidate is None or not lo < candidate < hi:
            candidate = lo + 0.5 * (hi - lo)
        else:
            candidate = min(max(candidate, lo + delta), hi - delta)

        fc = _evaluate(f, candidate)
        evaluations += 1
        iterations += 1
        if fc == 0.0:
            return RootResult(candidate, 0.0, iterations, evaluations, (candidate, candidate))
        history.append((candidate, fc))
        if (fc < 0.0) == (flo < 0.0):
            lo, flo = candidate, fc
        else:
            hi, fhi = candidate, fc


def bisect(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    xtol: float = 1e-12,
    max_iter: int = 200,
    side: Side = Side.ANY,
) -> RootResult:
    """Find a root of ``f`` in ``[a, b]`` by bisection.

    Args:
        f: Continuous scalar function.
        a: One end of the interval, in the unit of the unknown.
        b: The other end of the interval.
        xtol: Absolute tolerance on the bracket width, in the unit of the unknown.
        max_iter: Maximum number of iterations.
        side: ``LEFT`` returns the lower end of the final bracket, ``RIGHT`` the upper end,
            ``ANY`` the end with the smaller ``|f|``.

    Returns:
        A :class:`RootResult` with the root ``x`` (unit of the unknown), ``f(x)``, the final
        ``bracket``, ``iterations`` and ``evaluations``.

    Raises:
        BracketError: ``f(a)`` and ``f(b)`` have the same sign.
        ConvergenceError: The tolerance was not met in ``max_iter`` iterations.
        ValueError: On invalid arguments.

    Example:
        >>> import math
        >>> round(bisect(lambda x: math.cos(x) - x, 0.0, 1.0).x, 9)
        0.739085133

    Reference:
        Burden and Faires, Numerical Analysis, 10th ed., section 2.1.
    """
    return _solve(f, a, b, order=0, xtol=xtol, max_iter=max_iter, side=side)


def brent(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    xtol: float = 1e-12,
    max_iter: int = 100,
    side: Side = Side.ANY,
) -> RootResult:
    """Find a root of ``f`` in ``[a, b]`` with Brent-style inverse quadratic interpolation.

    The bracket is kept valid throughout and bisection is used whenever interpolation makes
    poor progress.

    Args:
        f: Continuous scalar function.
        a: One end of the interval, in the unit of the unknown.
        b: The other end of the interval.
        xtol: Absolute tolerance on the bracket width, in the unit of the unknown.
        max_iter: Maximum number of iterations.
        side: ``LEFT`` returns the lower end of the final bracket, ``RIGHT`` the upper end,
            ``ANY`` the end with the smaller ``|f|``.

    Returns:
        A :class:`RootResult` with the root ``x`` (unit of the unknown), ``f(x)``, the final
        ``bracket``, ``iterations`` and ``evaluations``.

    Raises:
        BracketError: ``f(a)`` and ``f(b)`` have the same sign.
        ConvergenceError: The tolerance was not met in ``max_iter`` iterations.
        ValueError: On invalid arguments.

    Example:
        >>> import math
        >>> round(brent(lambda x: math.cos(x) - x, 0.0, 1.0).x, 9)
        0.739085133

    Reference:
        Brent, Algorithms for Minimization without Derivatives, 1973, chapter 4.
    """
    return _solve(f, a, b, order=3, xtol=xtol, max_iter=max_iter, side=side)


def bracketing_brent(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    order: int = 5,
    xtol: float = 1e-12,
    max_iter: int = 100,
    side: Side = Side.ANY,
) -> RootResult:
    """Find a root with bracketed inverse interpolation of up to ``order`` points.

    Args:
        f: Continuous scalar function.
        a: One end of the interval, in the unit of the unknown.
        b: The other end of the interval.
        xtol: Absolute tolerance on the bracket width, in the unit of the unknown.
        max_iter: Maximum number of iterations.
        order: Number of most recent points used for inverse polynomial interpolation
            (at least 2).
        side: ``LEFT`` returns the lower end of the final bracket, ``RIGHT`` the upper end,
            ``ANY`` the end with the smaller ``|f|``.

    Returns:
        A :class:`RootResult` with the root ``x`` (unit of the unknown), ``f(x)``, the final
        ``bracket``, ``iterations`` and ``evaluations``.

    Raises:
        BracketError: ``f(a)`` and ``f(b)`` have the same sign.
        ConvergenceError: The tolerance was not met in ``max_iter`` iterations.
        ValueError: On invalid arguments.

    Example:
        >>> import math
        >>> round(bracketing_brent(lambda x: math.cos(x) - x, 0.0, 1.0).x, 9)
        0.739085133

    Reference:
        Hipparchus BracketingNthOrderBrentSolver; Brent, Algorithms for Minimization
        without Derivatives, 1973.
    """
    if order < 2:
        raise ValueError("order must be at least 2")
    return _solve(f, a, b, order=order, xtol=xtol, max_iter=max_iter, side=side)


def find_bracket(
    f: Callable[[float], float],
    x0: float,
    *,
    lower: float = -np.inf,
    upper: float = np.inf,
    max_iter: int = 50,
) -> tuple[float, float]:
    """Expand outward from ``x0`` until ``f`` changes sign.

    The search interval grows geometrically on both sides of ``x0`` and is clipped to
    ``[lower, upper]``.

    Args:
        f: Continuous scalar function.
        x0: Starting point, in the unit of the unknown.
        lower: Lowest allowed value of the bracket.
        upper: Highest allowed value of the bracket.
        max_iter: Maximum number of expansions.

    Returns:
        ``(a, b)`` with ``a <= b`` and a sign change (or zero) of ``f`` between them.

    Raises:
        BracketError: No sign change was found within ``max_iter`` expansions or the limits.
        ValueError: On invalid arguments.

    Example:
        >>> a, b = find_bracket(lambda x: x - 5.0, 0.0)
        >>> a <= 5.0 <= b
        True

    Reference:
        Press et al., Numerical Recipes, 3rd ed., section 9.1 (zbrac).
    """
    x0 = float(x0)
    if not math.isfinite(x0):
        raise ValueError("x0 must be finite")
    if not lower <= x0 <= upper:
        raise ValueError("x0 must lie within [lower, upper]")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    f0 = _evaluate(f, x0)
    if f0 == 0.0:
        return x0, x0
    lo_x, lo_f = x0, f0
    hi_x, hi_f = x0, f0
    step = 0.01 * max(1.0, abs(x0))
    for _ in range(max_iter):
        new_lo = max(lo_x - step, lower)
        new_hi = min(hi_x + step, upper)
        if new_lo == lo_x and new_hi == hi_x:
            break
        if new_lo != lo_x:
            f_new = _evaluate(f, new_lo)
            if f_new == 0.0 or (f_new < 0.0) != (lo_f < 0.0):
                return new_lo, lo_x
            lo_x, lo_f = new_lo, f_new
        if new_hi != hi_x:
            f_new = _evaluate(f, new_hi)
            if f_new == 0.0 or (f_new < 0.0) != (hi_f < 0.0):
                return hi_x, new_hi
            hi_x, hi_f = new_hi, f_new
        step *= 1.6
    raise BracketError(
        f"no sign change found around x0={x0!r} in [{lo_x!r}, {hi_x!r}]",
        interval=(lo_x, hi_x),
        values=(lo_f, hi_f),
    )
