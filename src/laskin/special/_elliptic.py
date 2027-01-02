"""Jacobi elliptic functions and Legendre elliptic integrals.

Convention for the whole module: every function takes the **parameter** ``m = k**2``, as
``scipy.special`` does, never the modulus ``k``.
"""
from __future__ import annotations

import scipy.special as sp

from laskin.special._common import ArrayLike, Real, apply, apply_multi

__all__ = ["ellipe", "ellipeinc", "ellipj", "ellipk", "ellipkinc"]


def ellipj(u: ArrayLike, m: ArrayLike) -> tuple[Real, Real, Real, Real]:
    """Jacobi elliptic functions sn, cn, dn and the amplitude φ of ``u``.

    Convention:
        The second argument is the parameter ``m`` (so ``m = k**2``), not the modulus ``k``.
        For modulus ``k`` call ``ellipj(u, k**2)``. Defined for ``0 <= m <= 1``; at
        ``m = 0`` they reduce to sin, cos, 1 and ``u``, and at ``m = 1`` to tanh, sech, sech
        and the Gudermannian.

    Args:
        u: Argument, real and dimensionless, scalar or array. Broadcast against ``m``.
        m: Parameter ``m = k**2`` in [0, 1], dimensionless.

    Returns:
        ``(sn, cn, dn, phi)``, each with the broadcast shape of ``u`` and ``m``. ``phi`` is
        in radians and satisfies ``sn = sin(phi)``.

    Raises:
        ValueError: If an argument is NaN, or ``m`` is outside [0, 1].

    Example:
        >>> from laskin.special import ellipj
        >>> sn, cn, dn, phi = ellipj(0.0, 0.5)
        >>> (sn, cn, dn, phi)
        (0.0, 1.0, 1.0, 0.0)

    Reference:
        Abramowitz and Stegun, chapter 16; ``scipy.special.ellipj``.
    """
    sn, cn, dn, ph = apply_multi("ellipj", sp.ellipj, u, m)
    return sn, cn, dn, ph


def ellipk(m: ArrayLike) -> Real:
    """Complete elliptic integral of the first kind, K(m) = ∫₀^(π/2) dθ / √(1 - m sin²θ).

    Convention:
        The argument is the parameter ``m`` (so ``m = k**2``), not the modulus ``k``. For
        modulus ``k`` call ``ellipk(k**2)``. Defined for ``m < 1``; K diverges at ``m = 1``.

    Args:
        m: Parameter ``m = k**2``, dimensionless, scalar or array. Must be below 1.

    Returns:
        K(m), with the shape of ``m``.

    Raises:
        ValueError: If ``m`` is NaN, ``m > 1`` (result NaN) or ``m = 1`` (result infinite).

    Example:
        >>> from laskin.special import ellipk
        >>> round(ellipk(0.5), 12)
        1.854074677301

    Reference:
        Abramowitz and Stegun, section 17.3; ``scipy.special.ellipk``.
    """
    return apply("ellipk", sp.ellipk, m)


def ellipe(m: ArrayLike) -> Real:
    """Complete elliptic integral of the second kind, E(m) = ∫₀^(π/2) √(1 - m sin²θ) dθ.

    Convention:
        The argument is the parameter ``m`` (so ``m = k**2``), not the modulus ``k``. For
        modulus ``k`` call ``ellipe(k**2)``. Defined for ``m <= 1``.

    Args:
        m: Parameter ``m = k**2``, dimensionless, scalar or array. Must not exceed 1.

    Returns:
        E(m), with the shape of ``m``.

    Raises:
        ValueError: If ``m`` is NaN or ``m > 1``.

    Example:
        >>> from laskin.special import ellipe
        >>> round(ellipe(0.5), 12)
        1.350643881048

    Reference:
        Abramowitz and Stegun, section 17.3; ``scipy.special.ellipe``.
    """
    return apply("ellipe", sp.ellipe, m)


def ellipkinc(phi: ArrayLike, m: ArrayLike) -> Real:
    """Incomplete elliptic integral of the first kind, F(φ | m) = ∫₀^φ dθ / √(1 - m sin²θ).

    Convention:
        The second argument is the parameter ``m`` (so ``m = k**2``), not the modulus ``k``.
        For modulus ``k`` call ``ellipkinc(phi, k**2)``.

    Args:
        phi: Amplitude in radians, scalar or array. Broadcast against ``m``.
        m: Parameter ``m = k**2``, dimensionless.

    Returns:
        F(φ | m) with the broadcast shape of ``phi`` and ``m``.

    Raises:
        ValueError: If an argument is NaN or the result is not finite (for example ``m > 1``
            with a large ``phi``, or ``m = 1`` with ``phi = π/2``).

    Example:
        >>> from laskin.special import ellipkinc
        >>> ellipkinc(0.0, 0.5)
        0.0

    Reference:
        Abramowitz and Stegun, section 17.2; ``scipy.special.ellipkinc``.
    """
    return apply("ellipkinc", sp.ellipkinc, phi, m)


def ellipeinc(phi: ArrayLike, m: ArrayLike) -> Real:
    """Incomplete elliptic integral of the second kind, E(φ | m) = ∫₀^φ √(1 - m sin²θ) dθ.

    Convention:
        The second argument is the parameter ``m`` (so ``m = k**2``), not the modulus ``k``.
        For modulus ``k`` call ``ellipeinc(phi, k**2)``.

    Args:
        phi: Amplitude in radians, scalar or array. Broadcast against ``m``.
        m: Parameter ``m = k**2``, dimensionless.

    Returns:
        E(φ | m) with the broadcast shape of ``phi`` and ``m``.

    Raises:
        ValueError: If an argument is NaN or the result is not finite.

    Example:
        >>> from laskin.special import ellipeinc
        >>> ellipeinc(0.0, 0.5)
        0.0

    Reference:
        Abramowitz and Stegun, section 17.2; ``scipy.special.ellipeinc``.
    """
    return apply("ellipeinc", sp.ellipeinc, phi, m)
