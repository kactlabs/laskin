"""Legendre polynomials and unnormalized associated Legendre functions."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.special as sp

from laskin.diff import Gradient, Hessian
from laskin.diff._chain import chain_unary
from laskin.special._common import (
    DERIVATIVE_TYPES,
    ArrayLike,
    Real,
    apply,
    reject_derivative_types,
)

__all__ = ["assoc_legendre_p", "assoc_legendre_pnorm", "legendre_p"]

Array = npt.NDArray[np.float64]


def _degree(name: str, n: ArrayLike) -> npt.NDArray[np.float64]:
    reject_derivative_types(name, n)
    arr = np.asarray(n, dtype=np.float64)
    if bool((arr != np.floor(arr)).any()) or bool((arr < 0).any()):
        raise ValueError(f"{name}: degree n must be a non-negative integer")
    return arr


def legendre_p(n: ArrayLike, x: ArrayLike) -> Real:
    """Legendre polynomial P_n(x).

    Args:
        n: Degree, a non-negative integer (scalar or array), dimensionless.
        x: Argument, real and dimensionless, scalar or array. Usually in [-1, 1].

    Returns:
        P_n(x) with the broadcast shape of ``n`` and ``x``.

    Raises:
        ValueError: If ``n`` is not a non-negative integer, an argument is NaN, or the
            result overflows.

    Example:
        >>> from laskin.special import legendre_p
        >>> legendre_p(2, 0.5)
        -0.125

    Reference:
        Abramowitz and Stegun, chapter 8; ``scipy.special.eval_legendre``.
    """
    return apply("legendre_p", sp.eval_legendre, _degree("legendre_p", n), x)


def _validate(
    name: str, n: ArrayLike, m: ArrayLike, x: Array, *, normalized: bool
) -> tuple[Array, Array, Array]:
    """Check degree, order and argument; return them as float arrays (not broadcast)."""
    n_arr = _degree(name, n)
    reject_derivative_types(name, m)
    m_arr = np.asarray(m, dtype=np.float64)
    if bool((m_arr != np.floor(m_arr)).any()):
        raise ValueError(f"{name}: order m must be an integer")
    if normalized and bool((m_arr < 0).any()):
        raise ValueError(f"{name}: order m must satisfy 0 <= m <= n")
    if bool((np.abs(m_arr) > n_arr).any()):
        raise ValueError(f"{name}: order m must satisfy |m| <= n")
    if bool(np.isnan(x).any()):
        raise ValueError(f"{name}: arguments must not contain NaN")
    if bool((np.abs(x) > 1).any()):
        raise ValueError(f"{name}: x must lie in [-1, 1]")
    return n_arr, m_arr, x


def _sign_pow(k: Array) -> Array:
    """``(-1)**k`` for integer-valued ``k``."""
    return np.where(np.mod(k, 2.0) == 0.0, 1.0, -1.0)


def _log_factorial_ratio(n: Array, m: Array) -> Array:
    """``log((n - m)! / (n + m)!)`` for ``0 <= m <= n``."""
    return np.asarray(sp.gammaln(n - m + 1.0) - sp.gammaln(n + m + 1.0), dtype=np.float64)


def _derivatives(
    n: Array,
    m: Array,
    x: Array,
    p: Array,
    p_next: Array,
    coeff: Array,
    pole_scale: Array,
) -> tuple[Array, Array]:
    """First and second derivative in ``x`` from ``P_n^m`` and ``P_(n+1)^m`` (``m >= 0``).

    Uses ``(1 - x²) P' = (n + 1) x P - coeff P_(n+1)`` and the Legendre equation for ``P''``.
    At ``x = ±1`` the derivatives of order ``m = 0`` follow from the polynomial values
    ``P_n'(1) = n (n + 1) / 2`` and ``P_n''(1) = (n - 1) n (n + 1) (n + 2) / 8``; for
    ``m > 0`` they are NaN (infinite or not given by the recurrence).
    """
    with np.errstate(all="ignore"):
        s = (1.0 - x) * (1.0 + x)
        d1 = ((n + 1.0) * x * p - coeff * p_next) / s
        d2 = (2.0 * x * d1 - (n * (n + 1.0) - m * m / s) * p) / s
        pole = s == 0.0
        pole0 = pole & (m == 0.0)
        e1 = np.where(x < 0, pole_scale * _sign_pow(n + 1.0), pole_scale) * n * (n + 1.0) / 2.0
        e2 = np.where(x < 0, _sign_pow(n), 1.0) * pole_scale
        e2 = e2 * (n - 1.0) * n * (n + 1.0) * (n + 2.0) / 8.0
        d1 = np.where(pole, np.where(pole0, e1, np.nan), d1)
        d2 = np.where(pole, np.where(pole0, e2, np.nan), d2)
    return np.asarray(d1, dtype=np.float64), np.asarray(d2, dtype=np.float64)


def _chain(x_in: Gradient | Hessian, value: Array, d1: Array, d2: Array) -> Any:
    return chain_unary(x_in, value, d1, lambda: d2)


def _pnorm_flat(n: npt.NDArray[np.int64], m: npt.NDArray[np.int64], x: Array) -> Array:
    """Fully normalized ``P_nm(x)`` for flat arrays of equal length, ``0 <= m <= n``.

    The sectoral seed ``P_mm`` comes from logarithms and is rescaled by ``exp(shift)`` so it
    cannot underflow. The recurrence in the degree then runs on scaled, bounded values
    (``|P_nm| <= sqrt(2 (2n + 1))``, so the scaled values stay below 1e302) and the result
    is unscaled at the end.
    """
    out = np.zeros(n.shape)
    if n.size == 0:
        return out
    mmax = int(m.max())
    k = np.arange(mmax + 1, dtype=np.float64)
    with np.errstate(all="ignore"):
        inc = 0.5 * np.log((2.0 * k + 1.0) / (2.0 * k))
    inc[0] = 0.0
    inc[1:2] = 0.5 * math.log(3.0)  # P_11 = sqrt(3) sin(theta)
    log_c = np.cumsum(inc)
    with np.errstate(all="ignore"):
        u = np.sqrt((1.0 - x) * (1.0 + x))
        log_p = np.where(m == 0, 0.0, log_c[m] + m * np.log(u))
        shift = np.clip(-log_p - 300.0, 0.0, 690.0)
        seed = np.exp(log_p + shift)
    unscale = np.exp(-shift)
    p1 = np.zeros(n.shape)
    p2 = np.zeros(n.shape)
    # Underflow to zero of values below 1e-308 is intended, so it does not warn.
    with np.errstate(under="ignore"):
        _recurrence(n, m, x, seed, unscale, out, p1, p2)
    return out


def _recurrence(
    n: npt.NDArray[np.int64],
    m: npt.NDArray[np.int64],
    x: Array,
    seed: Array,
    unscale: Array,
    out: Array,
    p1: Array,
    p2: Array,
) -> None:
    for deg in range(int(n.max()) + 1):
        cur = np.zeros(n.shape)
        cur[m == deg] = seed[m == deg]
        i1 = np.flatnonzero(m + 1 == deg)
        cur[i1] = math.sqrt(2.0 * deg + 1.0) * x[i1] * p1[i1]
        ig = np.flatnonzero(m + 1 < deg)
        if ig.size:
            mm = m[ig].astype(np.float64)
            a = np.sqrt((2.0 * deg - 1.0) * (2.0 * deg + 1.0) / ((deg - mm) * (deg + mm)))
            b = np.sqrt(
                (2.0 * deg + 1.0)
                * (deg + mm - 1.0)
                * (deg - mm - 1.0)
                / ((2.0 * deg - 3.0) * (deg + mm) * (deg - mm))
            )
            cur[ig] = a * x[ig] * p1[ig] - b * p2[ig]
        hit = n == deg
        out[hit] = cur[hit] * unscale[hit]
        p2, p1 = p1, cur


def _pnorm(n: Array, m: Array, x: Array) -> Array:
    """Broadcast ``n``, ``m``, ``x`` and evaluate :func:`_pnorm_flat`."""
    nb, mb, xb = np.broadcast_arrays(n, m, x)
    flat = _pnorm_flat(nb.reshape(-1).astype(np.int64), mb.reshape(-1).astype(np.int64),
                       xb.reshape(-1))
    return flat.reshape(nb.shape)


def assoc_legendre_pnorm(n: ArrayLike, m: ArrayLike, x: Any) -> Any:
    """Fully normalized associated Legendre function P̄_nm(x), stable to degree 360 and beyond.

    P̄_nm(x) = sqrt((2 - δ_m0) (2n + 1) (n - m)! / (n + m)!) P_n^m(x), where P_n^m is the
    associated Legendre function without the Condon-Shortley phase. This is the geodesy
    convention: ``∫ P̄_nm² dx`` over [-1, 1] is 2 for m = 0 and 4 for m > 0, and
    ``|P̄_nm| <= sqrt(2 (2n + 1))``. The unnormalized function of
    :func:`assoc_legendre_p` equals ``(-1)**m P̄_nm / sqrt((2 - δ_m0)(2n + 1)(n - m)!/(n + m)!)``.

    The recurrence runs on normalized values, so nothing overflows at high degree. The
    sectoral seed P̄_mm is rescaled, so it does not underflow near the poles; values below
    about 1e-308 are returned as 0.

    ``x`` may also be a ``Gradient`` or ``Hessian``. The result then has the same type, with
    the first and second derivative in ``x`` from the recurrence and the Legendre equation.
    At ``x = ±1`` the derivatives of order ``m = 0`` are exact and those of order ``m > 0``
    are NaN. Close to ±1 the derivatives lose accuracy (division by ``1 - x²``). ``n`` and
    ``m`` are integers and cannot be derivative types.

    Args:
        n: Degree, a non-negative integer (scalar or array), dimensionless.
        m: Order, an integer with ``0 <= m <= n``, dimensionless.
        x: Argument in [-1, 1], dimensionless (``cos`` of the colatitude). Scalar or array,
            plain or derivative type.

    Returns:
        P̄_nm(x), dimensionless, with the broadcast shape of ``n``, ``m`` and ``x``. A float
        for scalar input.

    Raises:
        ValueError: If ``n`` is not a non-negative integer, ``m`` is not an integer with
            ``0 <= m <= n``, ``x`` is outside [-1, 1] or NaN.
        TypeError: If ``n`` or ``m`` is a derivative type.

    Example:
        >>> from laskin.special import assoc_legendre_pnorm
        >>> round(assoc_legendre_pnorm(1, 1, 0.0), 12)
        1.732050807569
        >>> round(assoc_legendre_pnorm(360, 360, 0.0), 3)
        6.547

    Reference:
        Holmes and Featherstone, "A unified approach to the Clenshaw summation and the
        recursive computation of very high degree and order normalised associated Legendre
        functions", J. Geodesy 76 (2002), 279-299; Heiskanen and Moritz, Physical Geodesy,
        section 1-11.
    """
    name = "assoc_legendre_pnorm"
    derivative = isinstance(x, DERIVATIVE_TYPES)
    x_val = np.asarray(x.value if derivative else x, dtype=np.float64)
    n_arr, m_arr, x_arr = _validate(name, n, m, x_val, normalized=True)
    value = _pnorm(n_arr, m_arr, x_arr)
    if not derivative:
        return float(value) if value.ndim == 0 else value
    nb, mb, xb = (np.broadcast_to(a, value.shape) for a in (n_arr, m_arr, x_arr))
    p_next = _pnorm(nb + 1.0, mb, xb)
    coeff = np.sqrt((2 * nb + 1.0) * (nb + 1.0 + mb) * (nb + 1.0 - mb) / (2 * nb + 3.0))
    coeff = np.asarray(coeff, dtype=np.float64)
    scale = np.asarray(np.sqrt(2 * nb + 1.0), dtype=np.float64)
    d1, d2 = _derivatives(nb, mb, xb, value, p_next, coeff, scale)
    return _chain(x, value, d1, d2)


def assoc_legendre_p(n: ArrayLike, m: ArrayLike, x: Any) -> Any:
    """Associated Legendre function P_n^m(x), not normalized, with the Condon-Shortley phase.

    P_n^m(x) = (-1)^m (1 - x²)^(m/2) d^m P_n / dx^m. For negative ``m``,
    P_n^-m = (-1)^m (n - m)! / (n + m)! P_n^m. For fully normalized functions use
    :func:`assoc_legendre_pnorm`.

    ``x`` may also be a ``Gradient`` or ``Hessian``; the result then has the same type, with
    derivatives in ``x``. At ``x = ±1`` they are NaN for ``m != 0``. ``n`` and ``m`` cannot be
    derivative types.

    Args:
        n: Degree, a non-negative integer (scalar or array), dimensionless.
        m: Order, an integer with ``|m| <= n``, dimensionless.
        x: Argument, real, in [-1, 1], dimensionless (for example ``cos`` of colatitude).
            Plain or derivative type.

    Returns:
        P_n^m(x) with the broadcast shape of ``n``, ``m`` and ``x``.

    Raises:
        ValueError: If ``n`` is not a non-negative integer, ``m`` is not an integer with
            ``|m| <= n``, ``x`` is outside [-1, 1] or NaN, or the result overflows.
        TypeError: If ``n`` or ``m`` is a derivative type.

    Example:
        >>> from laskin.special import assoc_legendre_p
        >>> round(assoc_legendre_p(1, 1, 0.0), 12)
        -1.0

    Reference:
        Abramowitz and Stegun, chapter 8; ``scipy.special.lpmv``.
    """
    name = "assoc_legendre_p"
    derivative = isinstance(x, DERIVATIVE_TYPES)
    x_val = np.asarray(x.value if derivative else x, dtype=np.float64)
    n_arr, m_arr, x_arr = _validate(name, n, m, x_val, normalized=False)
    value = apply(name, lambda mm, nn, xx: sp.lpmv(mm, nn, xx), m_arr, n_arr, x_arr)
    if not derivative:
        return value
    val = np.asarray(value, dtype=np.float64)
    nb, mb, xb = (np.broadcast_to(a, val.shape) for a in (n_arr, m_arr, x_arr))
    am = np.abs(mb)
    with np.errstate(all="ignore"):
        # Work with the order |m| and convert: P_n^-m = (-1)^m (n-m)!/(n+m)! P_n^m.
        pos = np.asarray(sp.lpmv(am, nb, xb), dtype=np.float64)
        pos_next = np.asarray(sp.lpmv(am, nb + 1.0, xb), dtype=np.float64)
        coeff = np.asarray(nb - am + 1.0, dtype=np.float64)
        d1, d2 = _derivatives(nb, am, xb, pos, pos_next, coeff, np.ones(val.shape))
        conv = np.where(
            mb < 0, _sign_pow(am) * np.exp(_log_factorial_ratio(nb, am)), 1.0
        )
    return _chain(x, val, d1 * conv, d2 * conv)
