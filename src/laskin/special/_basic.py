"""Gamma, beta and error functions (wrappers around ``scipy.special``)."""
from __future__ import annotations

from typing import Any

import scipy.special as sp

from laskin.special._common import ArrayLike, Real, apply, apply_differentiable

__all__ = ["beta", "betaln", "erf", "erfc", "erfcinv", "erfinv", "gamma", "gammaln"]


def gamma(x: Any) -> Any:
    """Gamma function Γ(x) for real ``x``.

    Accepts plain input and the derivative types ``Gradient`` and ``Hessian``. A
    derivative-type input returns the same type, with closed-form derivatives.

    Args:
        x: Real argument, dimensionless, scalar or array of any shape.

    Returns:
        Γ(x), a float for a scalar ``x`` and an array of the same shape otherwise.

    Raises:
        ValueError: If ``x`` is NaN, is zero or a negative integer (a pole), or if the result
            overflows (about ``x > 171.6``).

    Example:
        >>> from laskin.special import gamma
        >>> gamma(5.0)
        24.0

    Reference:
        Abramowitz and Stegun, section 6.1; ``scipy.special.gamma``.
    """
    return apply_differentiable("gamma", sp.gamma, x)


def gammaln(x: Any) -> Any:
    """Natural logarithm of the absolute value of the gamma function, ``log|Γ(x)|``.

    Accepts plain input and the derivative types ``Gradient`` and ``Hessian``. A
    derivative-type input returns the same type, with closed-form derivatives.

    Args:
        x: Real argument, dimensionless, scalar or array of any shape.

    Returns:
        ``log|Γ(x)|``, with the shape of ``x``.

    Raises:
        ValueError: If ``x`` is NaN or is zero or a negative integer (a pole).

    Example:
        >>> from laskin.special import gammaln
        >>> round(gammaln(10.0), 10)
        12.8018274801

    Reference:
        Abramowitz and Stegun, section 6.1; ``scipy.special.gammaln``.
    """
    return apply_differentiable("gammaln", sp.gammaln, x)


def beta(a: ArrayLike, b: ArrayLike) -> Real:
    """Beta function B(a, b) = Γ(a) Γ(b) / Γ(a + b).

    Args:
        a: First argument, dimensionless. Broadcast against ``b``.
        b: Second argument, dimensionless.

    Returns:
        B(a, b) with the broadcast shape of ``a`` and ``b``.

    Raises:
        ValueError: If an argument is NaN, at a pole, or the result overflows.

    Example:
        >>> from laskin.special import beta
        >>> beta(2.0, 3.0)
        0.08333333333333333

    Reference:
        Abramowitz and Stegun, section 6.2; ``scipy.special.beta``.
    """
    return apply("beta", sp.beta, a, b)


def betaln(a: ArrayLike, b: ArrayLike) -> Real:
    """Natural logarithm of the absolute value of the beta function, ``log|B(a, b)|``.

    Args:
        a: First argument, dimensionless. Broadcast against ``b``.
        b: Second argument, dimensionless.

    Returns:
        ``log|B(a, b)|`` with the broadcast shape of ``a`` and ``b``.

    Raises:
        ValueError: If an argument is NaN or the result is not finite.

    Example:
        >>> from laskin.special import betaln
        >>> round(betaln(2.0, 3.0), 10)
        -2.4849066498

    Reference:
        Abramowitz and Stegun, section 6.2; ``scipy.special.betaln``.
    """
    return apply("betaln", sp.betaln, a, b)


def erf(x: Any) -> Any:
    """Error function erf(x) = 2/√π ∫₀ˣ exp(-t²) dt.

    Accepts plain input and the derivative types ``Gradient`` and ``Hessian``. A
    derivative-type input returns the same type, with closed-form derivatives.

    Args:
        x: Real argument, dimensionless, scalar or array. ±infinity is allowed.

    Returns:
        erf(x), in [-1, 1], with the shape of ``x``.

    Raises:
        ValueError: If ``x`` is NaN.

    Example:
        >>> from laskin.special import erf
        >>> round(erf(1.0), 12)
        0.84270079295

    Reference:
        Abramowitz and Stegun, section 7.1; ``scipy.special.erf``.
    """
    return apply_differentiable("erf", sp.erf, x)


def erfc(x: Any) -> Any:
    """Complementary error function erfc(x) = 1 - erf(x), accurate for large ``x``.

    Accepts plain input and the derivative types ``Gradient`` and ``Hessian``. A
    derivative-type input returns the same type, with closed-form derivatives.

    Args:
        x: Real argument, dimensionless, scalar or array. ±infinity is allowed.

    Returns:
        erfc(x), in [0, 2], with the shape of ``x``.

    Raises:
        ValueError: If ``x`` is NaN.

    Example:
        >>> from laskin.special import erfc
        >>> erfc(0.0)
        1.0

    Reference:
        Abramowitz and Stegun, section 7.1; ``scipy.special.erfc``.
    """
    return apply_differentiable("erfc", sp.erfc, x)


def erfinv(y: Any) -> Any:
    """Inverse error function: the ``x`` with ``erf(x) = y``.

    Accepts plain input and the derivative types ``Gradient`` and ``Hessian``. A
    derivative-type input returns the same type, with closed-form derivatives.

    Args:
        y: Value in the open interval (-1, 1), dimensionless, scalar or array.

    Returns:
        ``x`` with the shape of ``y``.

    Raises:
        ValueError: If ``y`` is NaN, or is outside (-1, 1) (the result is then NaN or
            infinite).

    Example:
        >>> from laskin.special import erfinv
        >>> erfinv(0.0)
        0.0

    Reference:
        ``scipy.special.erfinv``; Giles, "Approximating the erfinv function" (2010).
    """
    return apply_differentiable("erfinv", sp.erfinv, y)


def erfcinv(y: Any) -> Any:
    """Inverse complementary error function: the ``x`` with ``erfc(x) = y``.

    Accepts plain input and the derivative types ``Gradient`` and ``Hessian``. A
    derivative-type input returns the same type, with closed-form derivatives.

    Args:
        y: Value in the open interval (0, 2), dimensionless, scalar or array.

    Returns:
        ``x`` with the shape of ``y``.

    Raises:
        ValueError: If ``y`` is NaN, or is outside (0, 2).

    Example:
        >>> from laskin.special import erfcinv
        >>> abs(erfcinv(1.0))
        0.0

    Reference:
        ``scipy.special.erfcinv``; Abramowitz and Stegun, section 7.1.
    """
    return apply_differentiable("erfcinv", sp.erfcinv, y)
