"""Correlated Gaussian vectors and first-order Gauss-Markov processes.

Every random function takes an explicit :class:`numpy.random.Generator`; no global
random state is read or written, so the same seed gives the same sequence for the
same dependency versions. Quantities are in any consistent unit: means carry that
unit, covariances its square, times and ``tau`` are in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from laskin.errors import DimensionError, SingularMatrixError
from laskin.stats._common import Array, finite_scalar

__all__ = ["GaussMarkovPath", "correlated_gaussian", "gauss_markov"]


@dataclass(frozen=True, slots=True)
class GaussMarkovPath:
    """A sampled Gauss-Markov process.

    Attributes:
        times: Sample times in seconds, shape ``(m,)``, strictly increasing, read-only.
        values: Process values at ``times``, in the unit of ``sigma``, shape ``(m,)``, read-only.
    """

    times: Array
    values: Array


def _require_generator(rng: object) -> np.random.Generator:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, received {type(rng).__name__}")
    return rng


def _factor(cov: Array) -> Array:
    """Return ``L`` with ``L @ L.T == cov`` for a symmetric positive semi-definite ``cov``."""
    try:
        return np.asarray(np.linalg.cholesky(cov), dtype=float)
    except np.linalg.LinAlgError:
        pass
    # Cholesky needs strict positive definiteness. Use the eigendecomposition for a
    # PSD-singular matrix, and reject a matrix with a genuinely negative eigenvalue.
    w, v = np.linalg.eigh(cov)
    tol = cov.shape[0] * np.finfo(float).eps * max(float(np.max(np.abs(w))), 1.0)
    if w[0] < -tol:
        raise SingularMatrixError(
            f"covariance is not positive semi-definite (smallest eigenvalue {w[0]:.3e})",
            rank=int(np.sum(w > tol)),
        )
    return np.asarray(v * np.sqrt(np.clip(w, 0.0, None)), dtype=float)


def correlated_gaussian(
    rng: np.random.Generator,
    mean: ArrayLike,
    covariance: ArrayLike,
    size: int = 1,
) -> Array:
    """Draw samples from a multivariate normal distribution.

    Uses the Cholesky factor of ``covariance``. A positive semi-definite but singular
    covariance is factored by eigendecomposition instead, so samples lie in its range.

    Args:
        rng: Random generator. It is advanced by the draw.
        mean: Mean vector, shape ``(n,)``, in the unit of the quantity.
        covariance: Symmetric positive semi-definite covariance, shape ``(n, n)``, in the
            unit squared.
        size: Number of samples, ``size >= 0``.

    Returns:
        Samples with shape ``(size, n)``, in the unit of ``mean``.

    Raises:
        TypeError: If ``rng`` is not a ``numpy.random.Generator``.
        DimensionError: If ``mean`` is not 1-D or ``covariance`` is not ``(n, n)``.
        ValueError: If inputs are not finite, ``covariance`` is not symmetric, or
            ``size`` is negative.
        SingularMatrixError: If ``covariance`` is not positive semi-definite.

    Example:
        >>> import numpy as np
        >>> from laskin.stats import correlated_gaussian
        >>> cov = [[1.0, 0.5], [0.5, 1.0]]
        >>> x = correlated_gaussian(np.random.default_rng(0), [0.0, 0.0], cov, 4)
        >>> x.shape
        (4, 2)

    Reference:
        Gentle, J. E. (2003). Random Number Generation and Monte Carlo Methods, 2nd ed.,
        section 7.4. Springer.
    """
    gen = _require_generator(rng)
    mu: Array = np.asarray(mean, dtype=float)
    cov: Array = np.asarray(covariance, dtype=float)
    if mu.ndim != 1:
        raise DimensionError((mu.size,), mu.shape, context="mean")
    n = mu.size
    if cov.shape != (n, n):
        raise DimensionError((n, n), cov.shape, context="covariance")
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
        raise ValueError("mean and covariance must be finite")
    if size < 0:
        raise ValueError(f"size must be non-negative, received {size}")
    scale = max(float(np.max(np.abs(cov))) if n else 0.0, 1.0)
    if not np.allclose(cov, cov.T, rtol=0.0, atol=1e-12 * scale):
        raise ValueError("covariance must be symmetric")
    factor = _factor((cov + cov.T) / 2.0)
    z = gen.standard_normal((size, n))
    out: Array = mu + z @ factor.T
    return out


def gauss_markov(
    rng: np.random.Generator,
    times: ArrayLike,
    *,
    tau: float,
    sigma: float,
    mean: float = 0.0,
    x0: float | None = None,
) -> GaussMarkovPath:
    """Sample a first-order Gauss-Markov (Ornstein-Uhlenbeck) process exactly.

    The process has stationary standard deviation ``sigma`` and correlation time
    ``tau``. Between samples ``dt`` apart it is advanced with the exact transition
    ``x' = mean + phi (x - mean) + sigma sqrt(1 - phi^2) w``, ``phi = exp(-dt / tau)``,
    ``w ~ N(0, 1)``, so there is no discretization error for any step size.

    Args:
        rng: Random generator. It is advanced by the draw.
        times: Sample times in seconds, shape ``(m,)``, strictly increasing.
        tau: Correlation time in seconds, ``tau > 0``.
        sigma: Stationary standard deviation, ``sigma >= 0``, in the unit of the process.
        mean: Stationary mean, in the unit of the process.
        x0: Value at ``times[0]``. If ``None``, it is drawn from the stationary
            distribution ``N(mean, sigma^2)``.

    Returns:
        A :class:`GaussMarkovPath` with read-only ``times`` and ``values`` of shape ``(m,)``.

    Raises:
        TypeError: If ``rng`` is not a ``numpy.random.Generator``.
        DimensionError: If ``times`` is not 1-D.
        ValueError: If ``tau`` is not positive, ``sigma`` is negative, any input is
            not finite, or ``times`` is not strictly increasing.

    Example:
        >>> import numpy as np
        >>> from laskin.stats import gauss_markov
        >>> p = gauss_markov(np.random.default_rng(0), [0.0, 1.0, 2.0], tau=10.0, sigma=1.0)
        >>> p.values.shape
        (3,)

    Reference:
        Gelb, A. (ed.) (1974). Applied Optimal Estimation, section 3.7. MIT Press.
    """
    gen = _require_generator(rng)
    t: Array = np.array(times, dtype=float)
    if t.ndim != 1:
        raise DimensionError((t.size,), t.shape, context="times")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing")
    tau_f = finite_scalar(tau, "tau")
    sigma_f = finite_scalar(sigma, "sigma")
    mu = finite_scalar(mean, "mean")
    if tau_f <= 0.0:
        raise ValueError(f"tau must be positive, received {tau_f}")
    if sigma_f < 0.0:
        raise ValueError(f"sigma must be non-negative, received {sigma_f}")
    values: Array = np.empty(t.size)
    if t.size:
        start = mu + sigma_f * gen.standard_normal() if x0 is None else finite_scalar(x0, "x0")
        values[0] = start
        phi = np.exp(-np.diff(t) / tau_f)
        noise = sigma_f * np.sqrt(1.0 - phi * phi) * gen.standard_normal(t.size - 1)
        for k in range(t.size - 1):
            values[k + 1] = mu + phi[k] * (values[k] - mu) + noise[k]
    t.flags.writeable = False
    values.flags.writeable = False
    return GaussMarkovPath(times=t, values=values)
