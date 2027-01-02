"""Covariance matrix adaptation evolution strategy (CMA-ES), written on NumPy.

This is the (mu/mu_w, lambda) strategy with rank-one and rank-mu covariance updates and
cumulative step-size adaptation. Bounds are handled by projecting samples onto the box.
Constraints are handled by feasibility ranking (Deb's rules): feasible points rank by
objective value before infeasible points, which rank by their violation.

Reference:
    Hansen, The CMA Evolution Strategy: A Tutorial, arXiv:1604.00772.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

__all__: list[str] = []


@dataclass(frozen=True)
class CmaOutcome:
    """Raw outcome of :func:`cma_es`; ``minimize`` turns it into an ``OptimizeResult``."""

    x: Array
    fun: float
    converged: bool
    reason: str


def cma_es(
    objective: Callable[[Array], float],
    violation: Callable[[Array], float],
    x0: Array,
    sigma0: float,
    bounds: tuple[Array, Array] | None,
    rng: np.random.Generator,
    tol: float,
    constraint_tol: float,
    max_iterations: int,
    population: int | None = None,
) -> CmaOutcome:
    """Minimize ``objective`` from ``x0`` with CMA-ES.

    Args:
        objective: Scalar objective of a point of shape ``(n,)``.
        violation: Largest constraint violation at a point; ``<= constraint_tol`` is feasible.
        x0: Start of the search distribution mean, shape ``(n,)``.
        sigma0: Initial step size, positive.
        bounds: Optional ``(lower, upper)`` arrays of shape ``(n,)``.
        rng: Source of all randomness.
        tol: Stop when the largest standard deviation of the search distribution is below it.
        constraint_tol: Feasibility threshold used for ranking.
        max_iterations: Maximum number of generations.
        population: Offspring per generation. Default ``4 + floor(3 ln n)``.

    Returns:
        The best point found (by feasibility rank), its objective value, whether the
        distribution collapsed, and the reason the search stopped.
    """
    n = x0.size
    lam = population if population is not None else 4 + int(3.0 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / float(np.sum(w**2))
    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    mean = x0.copy()
    sigma = sigma0
    cov = np.eye(n)
    pc = np.zeros(n)
    ps = np.zeros(n)
    eigvec = np.eye(n)
    eigval = np.ones(n)  # sqrt of the eigenvalues of cov

    best_key: tuple[int, float] = (2, np.inf)
    best_x = x0.copy()
    best_f = np.nan

    def rank_key(f: float, v: float) -> tuple[int, float]:
        if not np.isfinite(v):
            return (2, np.inf)
        if v > constraint_tol:
            return (1, v)
        return (0, f if np.isfinite(f) else np.inf)

    for generation in range(1, max_iterations + 1):
        z = rng.standard_normal((lam, n))
        x = mean + sigma * ((z * eigval) @ eigvec.T)
        if bounds is not None:
            x = np.clip(x, bounds[0], bounds[1])
        y = (x - mean) / sigma
        fs = np.empty(lam)
        keys: list[tuple[int, float]] = []
        for k in range(lam):
            fs[k] = objective(x[k])
            keys.append(rank_key(float(fs[k]), violation(x[k])))
        order = sorted(range(lam), key=lambda k: (keys[k], k))
        if keys[order[0]] < best_key:
            best_key = keys[order[0]]
            best_x = x[order[0]].copy()
            best_f = float(fs[order[0]])

        idx = order[:mu]
        y_w = w @ y[idx]
        mean = mean + sigma * y_w
        if bounds is not None:
            mean = np.clip(mean, bounds[0], bounds[1])
        inv_sqrt_y = eigvec @ ((eigvec.T @ y_w) / eigval)
        ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * inv_sqrt_y
        hsig = float(
            np.linalg.norm(ps) / np.sqrt(1.0 - (1.0 - cs) ** (2 * generation)) / chi_n
            < 1.4 + 2.0 / (n + 1.0)
        )
        pc = (1.0 - cc) * pc + hsig * np.sqrt(cc * (2.0 - cc) * mueff) * y_w
        rank_mu = (y[idx].T * w) @ y[idx]
        cov = (
            (1.0 - c1 - cmu + (1.0 - hsig) * c1 * cc * (2.0 - cc)) * cov
            + c1 * np.outer(pc, pc)
            + cmu * rank_mu
        )
        sigma *= float(np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)))

        cov = (cov + cov.T) / 2.0
        values, eigvec = np.linalg.eigh(cov)
        if not (np.all(np.isfinite(values)) and np.isfinite(sigma)) or values.min() <= 0.0:
            return CmaOutcome(best_x, best_f, False, "search distribution degenerated")
        if values.max() / values.min() > 1e14:
            return CmaOutcome(best_x, best_f, False, "covariance condition number exceeds 1e14")
        eigval = np.sqrt(values)
        if sigma * float(np.sqrt(np.max(np.diag(cov)))) < tol:
            return CmaOutcome(best_x, best_f, True, "step size below tolerance")

    return CmaOutcome(best_x, best_f, False, f"maximum of {max_iterations} generations reached")
