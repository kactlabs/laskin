"""Open root finding: secant and Newton. These methods do not keep a bracket."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from laskin.diff import Gradient, variables
from laskin.errors import ConvergenceError
from laskin.roots._bracketed import RootResult

__all__ = ["newton", "secant"]

_EPS = float(np.finfo(float).eps)


def _check(xtol: float, max_iter: int, *starts: float) -> list[float]:
    values = [float(x) for x in starts]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("starting points must be finite")
    if not xtol > 0.0:
        raise ValueError("xtol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    return values


def _tolerance(xtol: float, x: float) -> float:
    return xtol + 4.0 * _EPS * abs(x)


def _fail(message: str, x: float, fx: float, iterations: int, evaluations: int) -> ConvergenceError:
    return ConvergenceError(
        message,
        best_estimate=RootResult(x, fx, iterations, evaluations, None),
        iterations=iterations,
    )


def secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    *,
    xtol: float = 1e-12,
    max_iter: int = 100,
) -> RootResult:
    """Find a root of ``f`` with the secant method.

    Args:
        f: Scalar function.
        x0: First starting point, in the unit of the unknown.
        x1: Second starting point.
        xtol: Absolute tolerance on the step (plus a few ulps of the root).
        max_iter: Maximum number of iterations.

    Returns:
        A :class:`RootResult` with ``bracket=None``.

    Raises:
        ValueError: On invalid arguments.
        ConvergenceError: If the secant line is horizontal, an iterate is not finite,
            or the tolerance is not met in ``max_iter`` iterations. The best estimate
            is a :class:`RootResult`.

    Example:
        >>> round(secant(lambda x: x * x - 2.0, 1.0, 2.0).x, 9)
        1.414213562

    Reference:
        Burden and Faires, Numerical Analysis, 10th ed., section 2.3.
    """
    xa, xb = _check(xtol, max_iter, x0, x1)
    fa = float(f(xa))
    fb = float(f(xb))
    evaluations = 2
    if fa == 0.0:
        return RootResult(xa, 0.0, 0, evaluations, None)
    if fb == 0.0:
        return RootResult(xb, 0.0, 0, evaluations, None)
    iterations = 0
    while True:
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise _fail("function value is not finite", xb, fb, iterations, evaluations)
        if iterations >= max_iter:
            raise _fail(
                f"no convergence to xtol={xtol!r} within {max_iter} iterations",
                xb,
                fb,
                iterations,
                evaluations,
            )
        if fb == fa:
            raise _fail("secant line is horizontal", xb, fb, iterations, evaluations)
        step = fb * (xb - xa) / (fb - fa)
        xc = xb - step
        iterations += 1
        if not math.isfinite(xc):
            raise _fail("iterate is not finite", xb, fb, iterations, evaluations)
        xa, fa = xb, fb
        xb, fb = xc, float(f(xc))
        evaluations += 1
        if fb == 0.0 or abs(step) <= _tolerance(xtol, xb):
            if not math.isfinite(fb):
                raise _fail("function value is not finite", xb, fb, iterations, evaluations)
            return RootResult(xb, fb, iterations, evaluations, None)


def _autodiff(f: Callable[[Any], Any], x: float) -> tuple[float, float]:
    out = f(variables(x))
    if isinstance(out, Gradient):
        return float(out.value), float(np.reshape(out.deriv, -1)[0])
    return float(out), 0.0


def newton(
    f: Callable[[Any], Any],
    x0: float,
    *,
    df: Callable[[float], float] | None = None,
    xtol: float = 1e-12,
    max_iter: int = 50,
) -> RootResult:
    """Find a root of ``f`` with Newton's method.

    Args:
        f: Scalar function. When ``df`` is ``None`` it is called with a
            :class:`~laskin.diff.Gradient` and must be written with operations that
            support it (arithmetic and ``numpy`` ufuncs in the rule table).
        x0: Starting point, in the unit of the unknown.
        df: Derivative of ``f``. If ``None``, it is computed with ``laskin.diff``.
        xtol: Absolute tolerance on the step (plus a few ulps of the root).
        max_iter: Maximum number of iterations.

    Returns:
        A :class:`RootResult` with ``bracket=None``. ``evaluations`` counts calls of ``f``
        (including those that also produce the derivative).

    Raises:
        ValueError: On invalid arguments.
        ConvergenceError: If the derivative is zero or not finite, an iterate is not
            finite, or the tolerance is not met in ``max_iter`` iterations. The best
            estimate is a :class:`RootResult`.

    Example:
        >>> round(newton(lambda x: x * x - 2.0, 1.0).x, 9)
        1.414213562

    Reference:
        Burden and Faires, Numerical Analysis, 10th ed., section 2.3.
    """
    (x,) = _check(xtol, max_iter, x0)

    def evaluate(point: float) -> tuple[float, float]:
        if df is None:
            return _autodiff(f, point)
        return float(f(point)), float(df(point))

    fx, dfx = evaluate(x)
    evaluations = 1
    iterations = 0
    while True:
        if fx == 0.0:
            return RootResult(x, 0.0, iterations, evaluations, None)
        if not (math.isfinite(fx) and math.isfinite(dfx)):
            raise _fail("function or derivative is not finite", x, fx, iterations, evaluations)
        if dfx == 0.0:
            raise _fail("derivative is zero", x, fx, iterations, evaluations)
        if iterations >= max_iter:
            raise _fail(
                f"no convergence to xtol={xtol!r} within {max_iter} iterations",
                x,
                fx,
                iterations,
                evaluations,
            )
        step = fx / dfx
        iterations += 1
        x_new = x - step
        if not math.isfinite(x_new):
            raise _fail("iterate is not finite", x, fx, iterations, evaluations)
        x = x_new
        fx, dfx = evaluate(x)
        evaluations += 1
        if abs(step) <= _tolerance(xtol, x):
            if not math.isfinite(fx):
                raise _fail("function value is not finite", x, fx, iterations, evaluations)
            return RootResult(x, fx, iterations, evaluations, None)
