"""Polynomial and harmonic curve fitting on top of :func:`linear_least_squares`.

Both fits build a design matrix and solve it by QR with column pivoting (never the
normal equations). Abscissae are in SI units (seconds for time) and angular
frequencies are in radians per unit of the abscissa (rad/s for time in seconds).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from laskin.errors import DimensionError
from laskin.fit._linear import Array, FitResult, _finite_array, linear_least_squares

__all__ = ["harmonic_fit", "polynomial_fit"]


def _abscissa_and_data(t: ArrayLike, y: ArrayLike) -> tuple[Array, Array]:
    t_arr = _finite_array(t, "t")
    y_arr = _finite_array(y, "y")
    if t_arr.ndim != 1:
        raise DimensionError((t_arr.size,), t_arr.shape, context="t")
    if y_arr.shape != t_arr.shape:
        raise DimensionError(t_arr.shape, y_arr.shape, context="y")
    return t_arr, y_arr


def polynomial_fit(
    t: ArrayLike,
    y: ArrayLike,
    degree: int,
    *,
    weights: ArrayLike | None = None,
    center: float = 0.0,
    scale: float = 1.0,
) -> FitResult:
    """Fit a polynomial ``y = sum_k c_k s^k`` with ``s = (t - center) / scale``.

    The design matrix is solved by pivoted QR, not the normal equations. For high
    degrees or abscissae far from zero (for example seconds since an epoch far in
    the past), choose ``center`` near the middle of the data and ``scale`` near half
    its span so that ``s`` lies roughly in ``[-1, 1]``; this keeps the columns well
    conditioned. With the defaults the coefficients are plain powers of ``t``.

    Args:
        t: Abscissae, shape ``(m,)``, in SI units (for example s).
        y: Observations, shape ``(m,)``, in the unit of the quantity fitted.
        degree: Polynomial degree, an integer ``>= 0``. The fit has ``degree + 1``
            coefficients.
        weights: Inverse variances, shape ``(m,)``, or an inverse covariance matrix,
            shape ``(m, m)``. Default: unweighted.
        center: Shift of the abscissa, same unit as ``t``. Default 0.
        scale: Scale of the abscissa, same unit as ``t``, nonzero and finite. Default 1.

    Returns:
        A :class:`FitResult`. ``x`` has shape ``(degree + 1,)`` and holds the
        coefficients in ascending order ``c_0, c_1, ..., c_degree``; ``c_k`` has the
        unit of ``y``. ``covariance`` has shape ``(degree + 1, degree + 1)`` in the
        same order. ``residuals`` are observed minus computed, shape ``(m,)``.

    Raises:
        DimensionError: If ``t`` is not 1-D or the shapes of ``y`` or ``weights``
            disagree with ``t``.
        ValueError: If ``degree`` is negative, ``scale`` is zero or not finite, or an
            input is not finite.
        SingularMatrixError: If the fit is rank deficient, for example fewer distinct
            abscissae than ``degree + 1``.

    Example:
        >>> import numpy as np
        >>> from laskin.fit import polynomial_fit
        >>> t = np.array([0.0, 1.0, 2.0, 3.0])
        >>> res = polynomial_fit(t, 1.0 + 2.0 * t + 0.5 * t**2, 2)
        >>> np.allclose(res.x, [1.0, 2.0, 0.5])
        True

    Reference:
        Bjorck, A. (1996). Numerical Methods for Least Squares Problems, SIAM,
        section 2.3 (polynomial fitting) and chapter 2 (QR with column pivoting).
    """
    if degree < 0:
        raise ValueError("degree must be >= 0")
    if not np.isfinite(center):
        raise ValueError("center must be finite")
    if not np.isfinite(scale) or scale == 0.0:
        raise ValueError("scale must be finite and nonzero")
    t_arr, y_arr = _abscissa_and_data(t, y)
    s = (t_arr - center) / scale
    design = np.vander(s, degree + 1, increasing=True)
    return linear_least_squares(design, y_arr, weights=weights)


def harmonic_fit(
    t: ArrayLike,
    y: ArrayLike,
    omegas: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    constant: bool = True,
) -> FitResult:
    """Fit ``y = c + sum_j (a_j cos(w_j t) + b_j sin(w_j t))`` with fixed frequencies.

    The angular frequencies ``w_j`` are supplied, not estimated, so the problem is
    linear in the amplitudes.

    Args:
        t: Abscissae, shape ``(m,)``, in SI units (for example s).
        y: Observations, shape ``(m,)``, in the unit of the quantity fitted.
        omegas: Angular frequencies, shape ``(k,)``, ``k >= 1``, in rad per unit of
            ``t`` (rad/s for time in s). Each must be finite and positive. Distinct
            frequencies are required.
        weights: Inverse variances, shape ``(m,)``, or an inverse covariance matrix,
            shape ``(m, m)``. Default: unweighted.
        constant: Include a constant term. Default True.

    Returns:
        A :class:`FitResult`. ``x`` holds, in this order, the constant ``c`` (only when
        ``constant`` is True) followed by the pairs ``a_1, b_1, a_2, b_2, ...`` (the
        cosine then sine amplitude for each frequency, in the order given). Its shape
        is ``(constant + 2k,)`` and every entry has the unit of ``y``. ``covariance``
        uses the same order. ``residuals`` are observed minus computed.

    Raises:
        DimensionError: If ``t`` is not 1-D, ``omegas`` is not 1-D, or the shapes of
            ``y`` or ``weights`` disagree with ``t``.
        ValueError: If ``omegas`` is empty, or contains a value that is not finite and
            positive, or an input is not finite.
        SingularMatrixError: If the fit is rank deficient, for example repeated
            frequencies, fewer samples than unknowns, or aliased frequencies.

    Example:
        >>> import numpy as np
        >>> from laskin.fit import harmonic_fit
        >>> t = np.linspace(0.0, 10.0, 25)
        >>> y = 1.0 + 2.0 * np.cos(0.8 * t) - 0.5 * np.sin(0.8 * t)
        >>> res = harmonic_fit(t, y, [0.8])
        >>> np.allclose(res.x, [1.0, 2.0, -0.5])
        True

    Reference:
        Bjorck, A. (1996). Numerical Methods for Least Squares Problems, SIAM,
        chapter 2 (QR with column pivoting); Montenbruck, O. and Gill, E. (2000).
        Satellite Orbits, Springer, section 8.1 (linear least-squares estimation).
    """
    t_arr, y_arr = _abscissa_and_data(t, y)
    w = _finite_array(omegas, "omegas")
    if w.ndim != 1:
        raise DimensionError((w.size,), w.shape, context="omegas")
    if w.size == 0:
        raise ValueError("omegas must contain at least one frequency")
    if np.any(w <= 0.0):
        raise ValueError("omegas must be positive")
    phase = np.outer(t_arr, w)
    pairs = np.empty((t_arr.size, 2 * w.size))
    pairs[:, 0::2] = np.cos(phase)
    pairs[:, 1::2] = np.sin(phase)
    design = np.column_stack([np.ones(t_arr.size), pairs]) if constant else pairs
    return linear_least_squares(design, y_arr, weights=weights)
