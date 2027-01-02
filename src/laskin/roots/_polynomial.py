"""Polynomial roots."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.errors import ConvergenceError

__all__ = ["polynomial_roots"]


def polynomial_roots(coefficients: ArrayLike) -> NDArray[np.complex128]:
    """All roots of a polynomial, as eigenvalues of its companion matrix.

    Args:
        coefficients: Real or complex coefficients of shape ``(n + 1,)``, highest degree first
            (``[a_n, ..., a_1, a_0]``). Leading zeros are ignored and trailing zeros
            give roots at zero.

    Returns:
        Complex array of the ``n`` roots (empty for a non-zero constant), ordered by
        real part, then imaginary part. Roots are in the unit of the variable.

    Raises:
        ValueError: If the coefficients are not a non-empty 1-D finite array, or are
            all zero.
        ConvergenceError: If the eigenvalue computation fails.

    Example:
        >>> polynomial_roots([1.0, 0.0, -1.0])
        array([-1.+0.j,  1.+0.j])

    Reference:
        Edelman and Murakami, Polynomial roots from companion matrix eigenvalues,
        Math. Comp. 64(210), 1995.
    """
    coeffs = np.asarray(coefficients)
    if coeffs.ndim != 1 or coeffs.size == 0:
        raise ValueError("coefficients must be a non-empty 1-D array")
    coeffs = coeffs.astype(np.complex128)
    if not np.all(np.isfinite(coeffs)):
        raise ValueError("coefficients must be finite")
    nonzero = np.flatnonzero(coeffs)
    if nonzero.size == 0:
        raise ValueError("at least one coefficient must be non-zero")
    coeffs = coeffs[nonzero[0] :]
    if coeffs.size == 1:
        return np.empty(0, dtype=np.complex128)
    try:
        roots = np.asarray(np.roots(coeffs), dtype=np.complex128)
    except np.linalg.LinAlgError as exc:
        raise ConvergenceError(
            "eigenvalue computation for the companion matrix did not converge",
            best_estimate=None,
            iterations=0,
        ) from exc
    order = np.lexsort((roots.imag, roots.real))
    return roots[order]
