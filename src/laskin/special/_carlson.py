"""Carlson symmetric elliptic integrals (wrappers around ``scipy.special``)."""
from __future__ import annotations

import scipy.special as sp

from laskin.special._common import ArrayLike, Real, apply

__all__ = ["carlson_rc", "carlson_rd", "carlson_rf", "carlson_rg", "carlson_rj"]


def carlson_rc(x: ArrayLike, y: ArrayLike) -> Real:
    """Carlson degenerate integral R_C(x, y) = R_F(x, y, y).

    Convention:
        Carlson forms take integral arguments, with no modulus or parameter. To convert a
        Legendre form with parameter m = k**2 use, for example, K(m) = R_F(0, 1 - m, 1).

    Args:
        x: First argument, real, ``x >= 0``. Broadcast against ``y``.
        y: Second argument, real, ``y != 0``.

    Returns:
        R_C(x, y) with the broadcast shape of ``x`` and ``y``.

    Raises:
        ValueError: If an argument is NaN or the result is not finite.

    Example:
        >>> from laskin.special import carlson_rc
        >>> carlson_rc(1.0, 1.0)
        1.0

    Reference:
        Carlson, Numerische Mathematik 33 (1979), 1-16; ``scipy.special.elliprc``.
    """
    return apply("carlson_rc", sp.elliprc, x, y)


def carlson_rd(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> Real:
    """Carlson integral of the second kind R_D(x, y, z) = R_J(x, y, z, z).

    Convention:
        Carlson forms take integral arguments, with no modulus or parameter. To convert a
        Legendre form with parameter m = k**2 use, for example, K(m) = R_F(0, 1 - m, 1).

    Args:
        x: Real, ``x >= 0``. Broadcast against ``y`` and ``z``.
        y: Real, ``y >= 0``. At most one of ``x`` and ``y`` may be zero.
        z: Real, ``z > 0``.

    Returns:
        R_D(x, y, z) with the broadcast shape of the arguments.

    Raises:
        ValueError: If an argument is NaN or the result is not finite (for example both
            ``x`` and ``y`` zero).

    Example:
        >>> from laskin.special import carlson_rd
        >>> carlson_rd(1.0, 1.0, 1.0)
        1.0

    Reference:
        Carlson, Numerische Mathematik 33 (1979), 1-16; ``scipy.special.elliprd``.
    """
    return apply("carlson_rd", sp.elliprd, x, y, z)


def carlson_rf(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> Real:
    """Carlson integral of the first kind R_F(x, y, z).

    Convention:
        Carlson forms take integral arguments, with no modulus or parameter. To convert a
        Legendre form with parameter m = k**2 use, for example, K(m) = R_F(0, 1 - m, 1).

    Args:
        x: Real, ``x >= 0``. Broadcast against ``y`` and ``z``.
        y: Real, ``y >= 0``.
        z: Real, ``z >= 0``. At most one of the three may be zero.

    Returns:
        R_F(x, y, z) with the broadcast shape of the arguments.

    Raises:
        ValueError: If an argument is NaN or the result is not finite (for example two
            arguments zero).

    Example:
        >>> from laskin.special import carlson_rf
        >>> carlson_rf(1.0, 1.0, 1.0)
        1.0

    Reference:
        Carlson, Numerische Mathematik 33 (1979), 1-16; ``scipy.special.elliprf``.
    """
    return apply("carlson_rf", sp.elliprf, x, y, z)


def carlson_rg(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> Real:
    """Carlson completely symmetric integral of the second kind R_G(x, y, z).

    Convention:
        Carlson forms take integral arguments, with no modulus or parameter. To convert a
        Legendre form with parameter m = k**2 use, for example, E(m) = 2 R_G(0, 1 - m, 1).

    Args:
        x: Real, ``x >= 0``. Broadcast against ``y`` and ``z``.
        y: Real, ``y >= 0``.
        z: Real, ``z >= 0``.

    Returns:
        R_G(x, y, z) with the broadcast shape of the arguments.

    Raises:
        ValueError: If an argument is NaN or the result is not finite.

    Example:
        >>> from laskin.special import carlson_rg
        >>> carlson_rg(1.0, 1.0, 1.0)
        1.0

    Reference:
        Carlson, Numerische Mathematik 33 (1979), 1-16; ``scipy.special.elliprg``.
    """
    return apply("carlson_rg", sp.elliprg, x, y, z)


def carlson_rj(x: ArrayLike, y: ArrayLike, z: ArrayLike, p: ArrayLike) -> Real:
    """Carlson integral of the third kind R_J(x, y, z, p).

    Convention:
        Carlson forms take integral arguments, with no modulus or parameter. To convert a
        Legendre form with parameter m = k**2 use, for example, K(m) = R_F(0, 1 - m, 1).

    Args:
        x: Real, ``x >= 0``. Broadcast against the other arguments.
        y: Real, ``y >= 0``.
        z: Real, ``z >= 0``. At most one of ``x``, ``y``, ``z`` may be zero.
        p: Real, ``p != 0``. A negative ``p`` gives the Cauchy principal value.

    Returns:
        R_J(x, y, z, p) with the broadcast shape of the arguments.

    Raises:
        ValueError: If an argument is NaN or the result is not finite.

    Example:
        >>> from laskin.special import carlson_rj
        >>> carlson_rj(1.0, 1.0, 1.0, 1.0)
        1.0

    Reference:
        Carlson, Numerische Mathematik 33 (1979), 1-16; ``scipy.special.elliprj``.
    """
    return apply("carlson_rj", sp.elliprj, x, y, z, p)
