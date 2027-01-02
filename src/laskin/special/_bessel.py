"""Bessel functions of real order and real argument (wrappers around ``scipy.special``)."""
from __future__ import annotations

import scipy.special as sp

from laskin.special._common import ArrayLike, Real, apply

__all__ = ["bessel_i", "bessel_j", "bessel_k", "bessel_y"]


def bessel_j(v: ArrayLike, x: ArrayLike) -> Real:
    """Bessel function of the first kind, J_v(x).

    Args:
        v: Order, real and dimensionless. Broadcast against ``x``.
        x: Argument, real and dimensionless. Negative ``x`` needs an integer ``v``.

    Returns:
        J_v(x) with the broadcast shape of ``v`` and ``x``.

    Raises:
        ValueError: If an argument is NaN or the result is not finite (for example negative
            ``x`` with non-integer ``v``).

    Example:
        >>> from laskin.special import bessel_j
        >>> round(bessel_j(0.0, 1.0), 12)
        0.765197686558

    Reference:
        Abramowitz and Stegun, chapter 9; ``scipy.special.jv``.
    """
    return apply("bessel_j", sp.jv, v, x)


def bessel_y(v: ArrayLike, x: ArrayLike) -> Real:
    """Bessel function of the second kind, Y_v(x).

    Args:
        v: Order, real and dimensionless. Broadcast against ``x``.
        x: Argument, real and dimensionless, strictly positive.

    Returns:
        Y_v(x) with the broadcast shape of ``v`` and ``x``.

    Raises:
        ValueError: If an argument is NaN, or ``x <= 0`` (Y_v is singular or complex there).

    Example:
        >>> from laskin.special import bessel_y
        >>> round(bessel_y(0.0, 1.0), 12)
        0.088256964216

    Reference:
        Abramowitz and Stegun, chapter 9; ``scipy.special.yv``.
    """
    return apply("bessel_y", sp.yv, v, x)


def bessel_i(v: ArrayLike, x: ArrayLike) -> Real:
    """Modified Bessel function of the first kind, I_v(x).

    Args:
        v: Order, real and dimensionless. Broadcast against ``x``.
        x: Argument, real and dimensionless. Negative ``x`` needs an integer ``v``.

    Returns:
        I_v(x) with the broadcast shape of ``v`` and ``x``.

    Raises:
        ValueError: If an argument is NaN or the result overflows or is undefined.

    Example:
        >>> from laskin.special import bessel_i
        >>> round(bessel_i(0.0, 1.0), 12)
        1.266065877752

    Reference:
        Abramowitz and Stegun, chapter 9; ``scipy.special.iv``.
    """
    return apply("bessel_i", sp.iv, v, x)


def bessel_k(v: ArrayLike, x: ArrayLike) -> Real:
    """Modified Bessel function of the second kind, K_v(x).

    Args:
        v: Order, real and dimensionless. Broadcast against ``x``.
        x: Argument, real and dimensionless, strictly positive.

    Returns:
        K_v(x) with the broadcast shape of ``v`` and ``x``.

    Raises:
        ValueError: If an argument is NaN, or ``x <= 0``.

    Example:
        >>> from laskin.special import bessel_k
        >>> round(bessel_k(0.0, 1.0), 12)
        0.421024438241

    Reference:
        Abramowitz and Stegun, chapter 9; ``scipy.special.kv``.
    """
    return apply("bessel_k", sp.kv, v, x)
