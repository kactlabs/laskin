"""Linear least squares through QR with column pivoting.

The problem ``min || W^(1/2) (b - A x) ||`` is solved on the row-scaled system, never
through the normal equations. With ``A P = Q R`` from a pivoted QR, the covariance is
``P (R^T R)^-1 P^T``, computed from the same ``R``.

A prior ``(x_prior, C)`` with ``C = L L^T`` adds the rows ``L^-1 x`` to the system and
``L^-1 x_prior`` to the right-hand side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as sla
from numpy.typing import ArrayLike, NDArray

from laskin.errors import DimensionError, SingularMatrixError

__all__ = ["FitResult", "Prior", "linear_least_squares"]

Array = NDArray[Any]


@dataclass(frozen=True)
class Prior:
    """A Gaussian prior estimate of the unknowns.

    Attributes:
        mean: Prior estimate, shape ``(n,)``.
        covariance: Prior covariance, shape ``(n, n)``, symmetric positive definite.
    """

    mean: Array
    covariance: Array


@dataclass(frozen=True)
class FitResult:
    """Result of a least-squares fit.

    Attributes:
        x: Solution, shape ``(n,)``.
        residuals: Observed minus computed, ``b - A x``, for the data rows only.
        rms: Root mean square of ``residuals`` (unweighted).
        covariance: Covariance of ``x``, shape ``(n, n)``, for the given weights and prior.
        rank: Numerical rank of the (weighted, prior-augmented) system.
        iterations: Number of iterations; 1 for a linear problem.
        reason: Why the method stopped.
    """

    x: Array
    residuals: Array
    rms: float
    covariance: Array
    rank: int
    iterations: int
    reason: str


def _finite_array(value: ArrayLike, name: str) -> Array:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _row_scaling(weights: ArrayLike, m: int) -> Array:
    """Return ``S`` with ``W = S^T S`` so that ``S (b - A x)`` is the weighted residual."""
    w = _finite_array(weights, "weights")
    if w.ndim == 1:
        if w.shape != (m,):
            raise DimensionError((m,), w.shape, context="weights")
        if np.any(w <= 0.0):
            raise ValueError("weights must be positive")
        return np.diag(np.sqrt(w))
    if w.shape != (m, m):
        raise DimensionError((m, m), w.shape, context="weights")
    try:
        lower = sla.cholesky(0.5 * (w + w.T), lower=True)
    except sla.LinAlgError as exc:
        raise SingularMatrixError("inverse covariance weights are not positive definite") from exc
    return np.asarray(lower.T)


def _prior_rows(prior: Prior, n: int) -> tuple[Array, Array]:
    mean = _finite_array(prior.mean, "prior.mean")
    cov = _finite_array(prior.covariance, "prior.covariance")
    if mean.shape != (n,):
        raise DimensionError((n,), mean.shape, context="prior.mean")
    if cov.shape != (n, n):
        raise DimensionError((n, n), cov.shape, context="prior.covariance")
    try:
        lower = sla.cholesky(0.5 * (cov + cov.T), lower=True)
    except sla.LinAlgError as exc:
        raise SingularMatrixError("prior covariance is not positive definite") from exc
    rows = sla.solve_triangular(lower, np.eye(n), lower=True)
    return np.asarray(rows), np.asarray(rows @ mean)


def linear_least_squares(
    a: ArrayLike,
    b: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    prior: Prior | None = None,
    rank_tol: float | None = None,
) -> FitResult:
    """Solve ``min || b - A x ||`` by QR with column pivoting.

    Args:
        a: Design matrix, shape ``(m, n)``.
        b: Observations, shape ``(m,)``.
        weights: Inverse variances, shape ``(m,)``, or a full inverse covariance
            matrix, shape ``(m, m)``. Default: unweighted.
        prior: Optional Gaussian prior on ``x``. It adds the rows ``L^-1 (x_prior - x)``
            where ``L L^T`` is the prior covariance.
        rank_tol: Relative tolerance on the diagonal of ``R``. A column counts when
            ``|R_ii| > rank_tol * |R_00|``. Default: ``max(rows, n) * eps``.

    Returns:
        A :class:`FitResult` with the solution, residuals (observed minus computed),
        RMS, covariance, rank, iteration count (1) and reason.

    Raises:
        DimensionError: If the shapes of ``a``, ``b``, ``weights`` or ``prior`` disagree.
        ValueError: If an input is not finite or diagonal weights are not positive.
        SingularMatrixError: If the system is rank deficient (``rank`` is set), or if
            weights or prior covariance are not positive definite.

    Example:
        >>> import numpy as np
        >>> from laskin.fit import linear_least_squares
        >>> t = np.array([0.0, 1.0, 2.0, 3.0])
        >>> res = linear_least_squares(np.column_stack([np.ones(4), t]), 1.0 + 2.0 * t)
        >>> np.allclose(res.x, [1.0, 2.0]), res.rank
        (True, 2)

    Reference:
        Bjorck, A. (1996). Numerical Methods for Least Squares Problems, SIAM,
        chapter 2 (QR with column pivoting) and chapter 4 (weights and constraints).
    """
    a_arr = _finite_array(a, "a")
    b_arr = _finite_array(b, "b")
    if a_arr.ndim != 2:
        raise DimensionError((a_arr.shape[0] if a_arr.ndim else 1, 1), a_arr.shape, context="a")
    m, n = a_arr.shape
    if b_arr.shape != (m,):
        raise DimensionError((m,), b_arr.shape, context="b")

    a_sys, b_sys = a_arr, b_arr
    if weights is not None:
        scale = _row_scaling(weights, m)
        a_sys, b_sys = scale @ a_sys, scale @ b_sys
    if prior is not None:
        p_rows, p_rhs = _prior_rows(prior, n)
        a_sys = np.vstack([a_sys, p_rows])
        b_sys = np.concatenate([b_sys, p_rhs])

    rows = a_sys.shape[0]
    tol = max(rows, n) * np.finfo(float).eps if rank_tol is None else rank_tol
    if n == 0 or rows == 0:
        raise DimensionError((1, 1), a_arr.shape, context="a")
    q, r, piv = sla.qr(a_sys, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    rank = int(np.count_nonzero(diag > tol * diag[0])) if diag[0] > 0.0 else 0
    if rank < n:
        raise SingularMatrixError(
            f"least-squares problem is rank deficient: rank {rank} < {n} unknowns",
            rank=rank,
        )

    z = sla.solve_triangular(r, q.T @ b_sys)
    x = np.empty(n)
    x[piv] = z
    r_inv = sla.solve_triangular(r, np.eye(n))
    cov_piv = r_inv @ r_inv.T
    covariance = np.empty((n, n))
    covariance[np.ix_(piv, piv)] = cov_piv

    residuals = b_arr - a_arr @ x
    rms = float(np.sqrt(np.mean(residuals**2)))
    return FitResult(
        x=x,
        residuals=residuals,
        rms=rms,
        covariance=covariance,
        rank=rank,
        iterations=1,
        reason="direct solution",
    )
