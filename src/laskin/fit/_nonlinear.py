"""Gauss-Newton and Levenberg-Marquardt for nonlinear least squares.

The residual is ``r(x) = observed - computed`` and the cost is
``||S r||^2 + ||L^-1 (x - x_prior)||^2`` with ``S^T S = W`` and ``L L^T`` the prior
covariance. Each step linearizes ``r`` at ``x`` and solves ``min ||S (r + J dx)||`` through
:func:`laskin.fit.linear_least_squares` (pivoted QR, never normal equations). The
prior is a prior on ``dx`` with mean ``x_prior - x``. Levenberg-Marquardt damping adds the
rows ``sqrt(lambda) D`` to the system, where ``D`` holds the column norms of ``S J``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin import diff
from laskin.errors import ConvergenceError, DimensionError, SingularMatrixError
from laskin.fit._linear import FitResult, Prior, _prior_rows, _row_scaling, linear_least_squares

__all__ = ["least_squares"]

Array = NDArray[Any]

_LAMBDA_START = 1e-3
_LAMBDA_FACTOR = 10.0
_LAMBDA_MAX = 1e16


def _residual_vector(residual: Callable[[Any], Any], x: Array, m: int | None) -> Array:
    r = np.asarray(residual(x), dtype=float)
    if r.ndim != 1 or (m is not None and r.shape != (m,)):
        raise DimensionError((m if m is not None else r.size,), r.shape, context="residual")
    return r


def _jacobian_matrix(
    residual: Callable[[Any], Any],
    jac: Callable[[Array], ArrayLike] | None,
    x: Array,
    m: int,
) -> Array:
    j = np.asarray(diff.jacobian(residual, x) if jac is None else jac(x), dtype=float)
    if j.shape != (m, x.size):
        raise DimensionError((m, x.size), j.shape, context="jacobian")
    if not np.all(np.isfinite(j)):
        raise ValueError("jacobian must be finite")
    return j


def least_squares(
    residual: Callable[[Any], Any],
    x0: ArrayLike,
    *,
    jacobian: Callable[[Array], ArrayLike] | None = None,
    weights: ArrayLike | None = None,
    prior: Prior | None = None,
    method: Literal["lm", "gauss-newton"] = "lm",
    rank_tol: float | None = None,
    tol: float = 1e-10,
    max_iterations: int = 100,
) -> FitResult:
    """Fit unknowns to data by Gauss-Newton or Levenberg-Marquardt.

    Args:
        residual: ``residual(x)`` returns the 1-D vector *observed minus computed*, shape
            ``(m,)``. Without ``jacobian`` it is called with seeded
            :class:`laskin.diff.Gradient` values, so write it with ``laskin`` operations.
        x0: Initial estimate, shape ``(n,)``.
        jacobian: Optional ``jacobian(x)`` returning ``d residual / d x``, shape ``(m, n)``.
            Default: forward-mode automatic differentiation of ``residual``.
        weights: Inverse variances, shape ``(m,)``, or a full inverse covariance matrix,
            shape ``(m, m)``. Default: unweighted.
        prior: Optional Gaussian prior on ``x``; it adds the rows ``L^-1 (x_prior - x)``
            with ``L L^T`` the prior covariance.
        method: ``"lm"`` (Levenberg-Marquardt, default) or ``"gauss-newton"`` (full steps).
        rank_tol: Relative rank tolerance of the linear steps; see
            :func:`laskin.fit.linear_least_squares`.
        tol: Convergence threshold. The fit has converged when the undamped step satisfies
            ``||dx|| <= tol * (||x|| + tol)``.
        max_iterations: Maximum number of steps.

    Returns:
        A :class:`FitResult`. ``residuals`` and ``rms`` cover the data rows only,
        ``covariance`` and ``rank`` come from the linearization at the solution,
        ``iterations`` counts the steps taken and ``reason`` states why it stopped.

    Raises:
        ConvergenceError: If no convergence within ``max_iterations`` or if Levenberg-Marquardt
            cannot reduce the cost. ``best_estimate`` is a :class:`FitResult` at the last
            point.
        SingularMatrixError: If the linearized problem is rank deficient (``rank`` is set) and
            no prior is given, or if weights or prior covariance are not positive definite.
        DimensionError: If shapes of ``x0``, the residual, the Jacobian or the weights disagree.
        ValueError: If ``method`` is unknown, an input is not finite, or ``tol`` or
            ``max_iterations`` is not positive.

    Example:
        >>> import numpy as np
        >>> import laskin as lk
        >>> from laskin.fit import least_squares
        >>> t = np.linspace(0.0, 1.0, 6)
        >>> y = 2.0 * np.exp(-1.5 * t)
        >>> res = least_squares(lambda p: y - p[0] * lk.exp(p[1] * t), [1.0, -1.0])
        >>> bool(np.allclose(res.x, [2.0, -1.5], atol=1e-6))
        True

    Reference:
        Nocedal and Wright, Numerical Optimization, 2nd ed., chapter 10;
        More, J. J. (1978). The Levenberg-Marquardt algorithm: implementation and theory.
    """
    if method not in ("lm", "gauss-newton"):
        raise ValueError(f"method must be 'lm' or 'gauss-newton', got {method!r}")
    if not tol > 0.0 or not np.isfinite(tol):
        raise ValueError("tol must be positive and finite")
    if isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    x = np.array(x0, dtype=float)
    if x.ndim != 1:
        raise DimensionError((x.size,), x.shape, context="x0")
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be non-empty and finite")
    n = x.size

    r = _residual_vector(residual, x, None)
    m = r.size
    scale = np.eye(m) if weights is None else _row_scaling(weights, m)
    p_rows, p_rhs = (None, None) if prior is None else _prior_rows(prior, n)

    def cost(xv: Array, rv: Array) -> float:
        if not np.all(np.isfinite(rv)):
            return float("inf")
        weighted = scale @ rv
        total = float(weighted @ weighted)
        if p_rows is not None and p_rhs is not None:
            pr = p_rows @ xv - p_rhs
            total += float(pr @ pr)
        return total

    def estimate(xv: Array, rv: Array, lin: FitResult, iterations: int, reason: str) -> FitResult:
        return FitResult(
            x=xv,
            residuals=rv,
            rms=float(np.sqrt(np.mean(rv**2))),
            covariance=lin.covariance,
            rank=lin.rank,
            iterations=iterations,
            reason=reason,
        )

    def shifted(xv: Array) -> Prior | None:
        if prior is None:
            return None
        return Prior(mean=prior.mean - xv, covariance=prior.covariance)

    def linearize(xv: Array, rv: Array) -> tuple[Array, Array, FitResult]:
        jw = scale @ _jacobian_matrix(residual, jacobian, xv, m)
        rw = scale @ rv
        return jw, rw, linear_least_squares(jw, -rw, prior=shifted(xv), rank_tol=rank_tol)

    current = cost(x, r)
    if not np.isfinite(current):
        raise ValueError("residual at x0 must be finite")
    damping = _LAMBDA_START
    for iteration in range(max_iterations + 1):
        jw, rw, gn = linearize(x, r)
        if float(np.linalg.norm(gn.x)) <= tol * (float(np.linalg.norm(x)) + tol):
            return estimate(x, r, gn, iteration, "step below tolerance")
        if iteration == max_iterations:
            break
        if method == "gauss-newton":
            x_new = x + gn.x
            r_new = _residual_vector(residual, x_new, m)
            if not np.isfinite(cost(x_new, r_new)):
                raise ConvergenceError(
                    "Gauss-Newton step produced a non-finite residual",
                    best_estimate=estimate(x, r, gn, iteration, "non-finite residual"),
                    iterations=iteration,
                )
        else:
            prior_dx = shifted(x)
            col_norm = np.linalg.norm(jw, axis=0)
            while True:
                if damping > _LAMBDA_MAX:
                    raise ConvergenceError(
                        "Levenberg-Marquardt cannot reduce the cost",
                        best_estimate=estimate(x, r, gn, iteration, "no cost reduction"),
                        iterations=iteration,
                    )
                aug = np.vstack([jw, np.sqrt(damping) * np.diag(col_norm)])
                rhs = np.concatenate([-rw, np.zeros(n)])
                try:
                    step = linear_least_squares(aug, rhs, prior=prior_dx, rank_tol=rank_tol).x
                except SingularMatrixError:
                    damping *= _LAMBDA_FACTOR
                    continue
                x_new = x + step
                r_new = _residual_vector(residual, x_new, m)
                if cost(x_new, r_new) < current:
                    damping = max(damping / _LAMBDA_FACTOR, np.finfo(float).tiny)
                    break
                damping *= _LAMBDA_FACTOR
        x, r = x_new, r_new
        current = cost(x, r)
    raise ConvergenceError(
        f"no convergence in {max_iterations} iterations",
        best_estimate=estimate(x, r, gn, max_iterations, "maximum iterations"),
        iterations=max_iterations,
    )
