"""Fixed rules: composite trapezoid, composite Simpson and Gauss-Legendre.

Each rule returns a :class:`QuadratureResult` whose ``error`` compares the rule with a
cheaper or coarser companion rule on the same nodes.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np
import numpy.typing as npt

from laskin.integrate._result import QuadratureResult, _evaluate, _finite_limits

__all__ = ["gauss_legendre", "simpson", "trapezoid"]


def _grid_values(f: Callable[[float], float], a: float, b: float, m: int) -> list[float]:
    """Integrand at ``m + 1`` equally spaced points from ``a`` to ``b``."""
    h = (b - a) / m
    return [_evaluate(f, a if i == 0 else (b if i == m else a + i * h)) for i in range(m + 1)]


def _trap(values: list[float], h: float) -> float:
    return h * (math.fsum(values) - 0.5 * (values[0] + values[-1]))


def trapezoid(f: Callable[[float], float], a: float, b: float, n: int) -> QuadratureResult:
    """Composite trapezoid rule with a Richardson error estimate.

    Computes the rule with ``n`` and ``2 n`` panels. The value returned is the ``2 n``-panel
    result, and the error estimate is ``|T(2n) - T(n)| / 3``, which is the leading error
    term for smooth integrands.

    Args:
        f: Integrand, called with a float and returning a finite float.
        a: Lower limit (finite), in the units of ``x``.
        b: Upper limit (finite), in the units of ``x``. May be below ``a``.
        n: Number of panels of the coarse rule, at least 1.

    Returns:
        ``QuadratureResult`` with ``evaluations = 2 n + 1``.

    Raises:
        ValueError: If a limit is not finite, ``n < 1``, or ``f`` returns a non-finite value.

    Example:
        >>> from laskin.integrate import trapezoid
        >>> round(trapezoid(lambda x: x, 0.0, 2.0, 4).value, 12)
        2.0

    Source:
        Press et al., *Numerical Recipes*, 3rd ed., section 4.2 (extended trapezoidal rule).
    """
    a, b = _finite_limits(a, b)
    if n < 1:
        raise ValueError("n must be at least 1")
    values = _grid_values(f, a, b, 2 * n)
    fine = _trap(values, (b - a) / (2 * n))
    coarse = _trap(values[::2], (b - a) / n)
    return QuadratureResult(fine, abs(fine - coarse) / 3.0, 2 * n + 1)


def simpson(f: Callable[[float], float], a: float, b: float, n: int) -> QuadratureResult:
    """Composite Simpson rule with a Richardson error estimate.

    Computes the rule with ``n`` and ``2 n`` panels. The value returned is the ``2 n``-panel
    result, and the error estimate is ``|S(2n) - S(n)| / 15``.

    Args:
        f: Integrand, called with a float and returning a finite float.
        a: Lower limit (finite), in the units of ``x``.
        b: Upper limit (finite), in the units of ``x``. May be below ``a``.
        n: Number of panels of the coarse rule. Must be even and at least 2.

    Returns:
        ``QuadratureResult`` with ``evaluations = 2 n + 1``.

    Raises:
        ValueError: If a limit is not finite, ``n`` is odd or below 2, or ``f`` returns a
            non-finite value.

    Example:
        >>> from laskin.integrate import simpson
        >>> round(simpson(lambda x: x**3, 0.0, 2.0, 2).value, 12)
        4.0

    Source:
        Press et al., *Numerical Recipes*, 3rd ed., section 4.2.
    """
    a, b = _finite_limits(a, b)
    if n < 2 or n % 2 != 0:
        raise ValueError("n must be an even integer of at least 2")

    def rule(values: list[float], m: int) -> float:
        h = (b - a) / m
        odd = math.fsum(values[1:-1:2])
        even = math.fsum(values[2:-1:2])
        return h / 3.0 * (values[0] + values[-1] + 4.0 * odd + 2.0 * even)

    values = _grid_values(f, a, b, 2 * n)
    fine = rule(values, 2 * n)
    coarse = rule(values[::2], n)
    return QuadratureResult(fine, abs(fine - coarse) / 15.0, 2 * n + 1)


@lru_cache(maxsize=128)
def _nodes(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    x, w = np.polynomial.legendre.leggauss(n)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _gauss(f: Callable[[float], float], a: float, b: float, n: int) -> float:
    x, w = _nodes(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    terms = [float(wi) * _evaluate(f, mid + half * float(xi)) for xi, wi in zip(x, w, strict=True)]
    return half * math.fsum(terms)


def gauss_legendre(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int,
    *,
    estimate_error: bool = True,
) -> QuadratureResult:
    """*n*-point Gauss-Legendre quadrature.

    The rule is exact for polynomials of degree ``2 n - 1`` or lower, to a relative error
    below 1e-12 for ``n`` up to 64. The error estimate is ``|G(n) - G(n // 2)|``, which
    overestimates the error of ``G(n)`` for smooth integrands.

    Args:
        f: Integrand, called with a float and returning a finite float.
        a: Lower limit (finite), in the units of ``x``.
        b: Upper limit (finite), in the units of ``x``. May be below ``a``.
        n: Number of nodes, at least 1 (at least 2 when ``estimate_error`` is true).
        estimate_error: Also evaluate the ``n // 2``-point rule to estimate the error. When
            false, ``error`` is ``nan`` and ``evaluations`` is ``n``.

    Returns:
        ``QuadratureResult`` with ``evaluations = n + n // 2`` (or ``n`` without an estimate).

    Raises:
        ValueError: If a limit is not finite, ``n`` is out of range, or ``f`` returns a
            non-finite value.

    Example:
        >>> import math
        >>> from laskin.integrate import gauss_legendre
        >>> round(gauss_legendre(math.exp, 0.0, 1.0, 8).value, 12)
        1.718281828459

    Source:
        Abramowitz and Stegun, *Handbook of Mathematical Functions*, 25.4.29. Nodes and
        weights come from ``numpy.polynomial.legendre.leggauss``.
    """
    a, b = _finite_limits(a, b)
    if n < 1:
        raise ValueError("n must be at least 1")
    if estimate_error and n < 2:
        raise ValueError("n must be at least 2 to estimate the error")
    value = _gauss(f, a, b, n)
    if not estimate_error:
        return QuadratureResult(value, math.nan, n)
    low = _gauss(f, a, b, n // 2)
    return QuadratureResult(value, abs(value - low), n + n // 2)
