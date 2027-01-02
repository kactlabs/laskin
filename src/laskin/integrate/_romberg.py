"""Romberg integration (own implementation)."""
from __future__ import annotations

import math
from collections.abc import Callable

from laskin.errors import ConvergenceError
from laskin.integrate._result import QuadratureResult, _evaluate, _finite_limits

__all__ = ["romberg"]


def romberg(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    max_level: int = 16,
) -> QuadratureResult:
    """Romberg integration: trapezoid halving with Richardson extrapolation.

    Level ``k`` uses ``2**k`` panels. The error estimate is the change of the diagonal entry
    between the last two levels. The result is accepted when that change is at most
    ``max(atol, rtol * |value|)``, and at least three levels have been computed.

    Args:
        f: Integrand, called with a float and returning a finite float.
        a: Lower limit (finite), in the units of ``x``.
        b: Upper limit (finite), in the units of ``x``. May be below ``a``.
        atol: Absolute tolerance, in the units of the integral. Must be non-negative.
        rtol: Relative tolerance. Must be non-negative. ``atol`` and ``rtol`` cannot both be 0.
        max_level: Highest level, at least 2. Costs ``2**max_level + 1`` evaluations.

    Returns:
        ``QuadratureResult`` with the diagonal estimate and its error.

    Raises:
        ValueError: If arguments are out of range or ``f`` returns a non-finite value.
        ConvergenceError: If the tolerance is not met by ``max_level``. ``best_estimate`` is
            the ``QuadratureResult`` of the last level and ``iterations`` is ``max_level``.

    Example:
        >>> import math
        >>> from laskin.integrate import romberg
        >>> round(romberg(math.exp, 0.0, 1.0).value, 9)
        1.718281828

    Source:
        Press et al., *Numerical Recipes*, 3rd ed., section 4.3 (Romberg integration).
    """
    a, b = _finite_limits(a, b)
    if atol < 0.0 or rtol < 0.0 or (atol == 0.0 and rtol == 0.0):
        raise ValueError("atol and rtol must be non-negative and not both zero")
    if max_level < 2:
        raise ValueError("max_level must be at least 2")
    h = b - a
    trap = 0.5 * h * (_evaluate(f, a) + _evaluate(f, b))
    evaluations = 2
    previous = [trap]
    result = QuadratureResult(trap, math.inf, evaluations)
    for level in range(1, max_level + 1):
        panels = 2 ** (level - 1)
        h *= 0.5
        mid = math.fsum(_evaluate(f, a + (2 * i + 1) * h) for i in range(panels))
        evaluations += panels
        row = [0.5 * previous[0] + h * mid]
        for k in range(1, level + 1):
            factor = 4.0**k
            row.append(row[k - 1] + (row[k - 1] - previous[k - 1]) / (factor - 1.0))
        error = abs(row[level] - previous[level - 1])
        result = QuadratureResult(row[level], error, evaluations)
        if level >= 2 and error <= max(atol, rtol * abs(row[level])):
            return result
        previous = row
    raise ConvergenceError(
        f"Romberg did not reach the tolerance in {max_level} levels "
        f"(error estimate {result.error:.3e})",
        best_estimate=result,
        iterations=max_level,
    )
