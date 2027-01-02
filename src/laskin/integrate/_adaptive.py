"""Adaptive Gauss-Kronrod quadrature (wraps SciPy's QUADPACK)."""
from __future__ import annotations

import math
from collections.abc import Callable

from scipy.integrate import quad

from laskin.errors import ConvergenceError
from laskin.integrate._result import QuadratureResult, _evaluate

__all__ = ["adaptive_gauss_kronrod"]


def adaptive_gauss_kronrod(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    max_subdivisions: int = 50,
) -> QuadratureResult:
    """Adaptive Gauss-Kronrod quadrature with a value and an error estimate.

    Wraps ``scipy.integrate.quad`` (QUADPACK ``QAGS``, 21-point Gauss-Kronrod with
    extrapolation; ``QAGI`` for infinite limits). The result is accepted when the error
    estimate is at most ``max(atol, rtol * |value|)``.

    Args:
        f: Integrand, called with a float and returning a finite float.
        a: Lower limit, in the units of ``x``. May be ``-inf``.
        b: Upper limit, in the units of ``x``. May be ``inf``.
        atol: Absolute tolerance, in the units of the integral. Non-negative.
        rtol: Relative tolerance. Non-negative. ``atol`` and ``rtol`` cannot both be 0.
        max_subdivisions: Maximum number of subintervals, at least 1.

    Returns:
        ``QuadratureResult`` with the integral, its error estimate and the evaluation count.

    Raises:
        ValueError: If arguments are out of range or ``f`` returns a non-finite value.
        ConvergenceError: If the tolerance is not met. ``best_estimate`` is the
            ``QuadratureResult`` reached, and ``iterations`` is the number of subdivisions
            allowed.

    Example:
        >>> import math
        >>> from laskin.integrate import adaptive_gauss_kronrod
        >>> round(adaptive_gauss_kronrod(lambda x: 1 / math.sqrt(x), 0.0, 1.0).value, 8)
        2.0

    Source:
        Piessens et al., *QUADPACK*, Springer, 1983. Kronrod, *Nodes and Weights of
        Quadrature Formulas*, 1965.
    """
    if math.isnan(a) or math.isnan(b):
        raise ValueError("integration limits must not be nan")
    if atol < 0.0 or rtol < 0.0 or (atol == 0.0 and rtol == 0.0):
        raise ValueError("atol and rtol must be non-negative and not both zero")
    if max_subdivisions < 1:
        raise ValueError("max_subdivisions must be at least 1")

    def checked(x: float) -> float:
        return _evaluate(f, x)

    output = quad(
        checked,
        a,
        b,
        epsabs=atol,
        epsrel=rtol,
        limit=max_subdivisions,
        full_output=1,
    )
    value, error, info = float(output[0]), float(output[1]), output[2]
    result = QuadratureResult(value, error, int(info["neval"]))
    if len(output) > 3:
        message = str(output[3]).split("\n", maxsplit=1)[0]
        raise ConvergenceError(
            f"adaptive Gauss-Kronrod did not reach the tolerance: {message}",
            best_estimate=result,
            iterations=max_subdivisions,
        )
    return result
