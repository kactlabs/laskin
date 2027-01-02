"""Lebedev quadrature on the unit sphere.

Source of the tables: ``scipy.integrate.lebedev_rule`` (SciPy >= 1.15, BSD-3-Clause). SciPy
translated R. Parrish's ``getLebedevSphere`` (MATLAB Central File Exchange 27097, BSD-3-Clause,
Copyright (c) 2010 Robert Parrish), which in turn implements V.I. Lebedev and D.N. Laikov,
"A quadrature formula for the sphere of the 131st algebraic order of accuracy", Doklady
Mathematics 59(3), 1999, pp. 477-481. Laskin calls the SciPy function and does not copy or
redistribute the tables, so only SciPy's own BSD-3-Clause licence applies to Laskin users.
The tables were not transcribed by hand, and no value here is invented.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.integrate import lebedev_rule as _scipy_lebedev_rule

from laskin.integrate._result import QuadratureResult

__all__ = ["LEBEDEV_ORDERS", "lebedev_integrate", "lebedev_rule"]

#: Supported orders (polynomial degree integrated exactly), as documented by SciPy.
LEBEDEV_ORDERS: tuple[int, ...] = (
    3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35,
    41, 47, 53, 59, 65, 71, 77, 83, 89, 95, 101, 107, 113, 119, 125, 131,
)  # fmt: skip


def lebedev_rule(order: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Lebedev points and weights on the unit sphere.

    Args:
        order: Polynomial degree integrated exactly. One of ``LEBEDEV_ORDERS``.

    Returns:
        ``(points, weights)``. ``points`` has shape ``(3, m)`` with unit Cartesian vectors
        (dimensionless). ``weights`` has shape ``(m,)`` and sums to ``4 pi`` (steradians).

    Raises:
        ValueError: If ``order`` is not supported.

    Example:
        >>> from laskin.integrate import lebedev_rule
        >>> points, weights = lebedev_rule(5)
        >>> points.shape
        (3, 14)

    Source:
        Lebedev and Laikov, Doklady Mathematics 59(3), 1999, via ``scipy.integrate``.
    """
    if order not in LEBEDEV_ORDERS:
        raise ValueError(f"unsupported Lebedev order {order}; supported: {LEBEDEV_ORDERS}")
    points, weights = _scipy_lebedev_rule(order)
    return np.asarray(points, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def _apply(
    f: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]], order: int
) -> tuple[float, int]:
    points, weights = lebedev_rule(order)
    values = np.asarray(f(points), dtype=np.float64)
    if values.shape != (points.shape[1],):
        raise ValueError(
            f"integrand must return shape {(points.shape[1],)}, received {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("integrand returned a non-finite value")
    return float(math.fsum(weights * values)), int(points.shape[1])


def lebedev_integrate(
    f: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]], order: int
) -> QuadratureResult:
    """Integrate a function over the unit sphere with a Lebedev rule.

    The error estimate is the difference from the next lower supported order, so it
    overestimates the error of the returned value for smooth integrands.

    Args:
        f: Integrand. Called once per rule with points of shape ``(3, m)`` and returning
            shape ``(m,)``.
        order: Lebedev order, one of ``LEBEDEV_ORDERS`` except 3 (which has no lower order).

    Returns:
        ``QuadratureResult`` with the integral over the sphere (area ``4 pi``) and
        ``evaluations`` equal to the points of both rules.

    Raises:
        ValueError: If ``order`` is unsupported or 3, or ``f`` returns a wrong shape or a
            non-finite value.

    Example:
        >>> import math
        >>> from laskin.integrate import lebedev_integrate
        >>> round(lebedev_integrate(lambda p: p[2] ** 2, 7).value / math.pi, 9)
        1.333333333

    Source:
        Lebedev and Laikov, Doklady Mathematics 59(3), 1999, via ``scipy.integrate``.
    """
    if order not in LEBEDEV_ORDERS:
        raise ValueError(f"unsupported Lebedev order {order}; supported: {LEBEDEV_ORDERS}")
    index = LEBEDEV_ORDERS.index(order)
    if index == 0:
        raise ValueError("order 3 has no lower order to estimate the error from; use order >= 5")
    value, count = _apply(f, order)
    lower, lower_count = _apply(f, LEBEDEV_ORDERS[index - 1])
    return QuadratureResult(value, abs(value - lower), count + lower_count)
