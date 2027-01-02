"""One ``minimize()`` and one ``OptimizeResult`` over the ``scipy.optimize`` methods.

The methods are one-dimensional Brent, Nelder-Mead, BFGS, sequential quadratic programming
(SLSQP) and linear programming (``linprog``, HiGHS). Gradient-based methods (BFGS and SQP)
that are not given a gradient get it from :mod:`laskin.diff`, including the Jacobians of
nonlinear constraints. Whatever SciPy reports, ``minimize`` rechecks every constraint and
bound on the returned point and withdraws ``success`` when one is violated beyond
``constraint_tol``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.optimize as _scipy_optimize
from numpy.typing import ArrayLike, NDArray

from laskin import diff
from laskin.diff import Gradient
from laskin.errors import ConvergenceError, DimensionError, SingularMatrixError
from laskin.optimize._cmaes import cma_es

__all__ = ["Constraint", "OptimizeResult", "minimize"]

Array = NDArray[np.float64]
_so: Any = _scipy_optimize  # SciPy stubs reject our dynamic call signatures
Method = Literal["brent", "nelder-mead", "bfgs", "sqp", "linprog", "cma-es"]
_METHODS = ("brent", "nelder-mead", "bfgs", "sqp", "linprog", "cma-es")
_GRADIENT_METHODS = ("bfgs", "sqp")


@dataclass(frozen=True)
class OptimizeResult:
    """Result shared by every optimizer.

    Attributes:
        x: Solution, shape ``(n,)``, read-only. Brent gives shape ``(1,)``.
        fun: Objective value at ``x``. ``nan`` when no solution point exists.
        success: ``True`` only if the method converged and every constraint and bound
            holds at ``x`` within the requested tolerance.
        reason: Why the method stopped, or which check failed.
        evaluations: Number of calls of the objective, including calls made with
            derivative seeds for automatic gradients. For ``linprog`` the number of
            solver iterations, which is 0 when presolve solves the problem.
    """

    x: Array
    fun: float
    success: bool
    reason: str
    evaluations: int

    def __post_init__(self) -> None:
        x = np.array(self.x, dtype=np.float64)
        x.setflags(write=False)
        object.__setattr__(self, "x", x)


@dataclass(frozen=True)
class Constraint:
    """A nonlinear constraint for the ``"sqp"`` method.

    Attributes:
        fun: ``fun(x)`` returning a scalar or 1-D array. Without ``jac`` it is called with
            seeded :class:`laskin.diff.Gradient` values, so write it with ``laskin`` operations.
        kind: ``"eq"`` for ``fun(x) == 0``, ``"ineq"`` for ``fun(x) >= 0``.
        jac: Optional ``jac(x)`` returning shape ``(m, n)``. Default: automatic.
    """

    fun: Callable[[Any], Any]
    kind: Literal["eq", "ineq"]
    jac: Callable[[Array], ArrayLike] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("eq", "ineq"):
            raise ValueError(f"kind must be 'eq' or 'ineq', got {self.kind!r}")


def _scalar(value: Any) -> float:
    arr = np.asarray(value.value if isinstance(value, Gradient) else value, dtype=np.float64)
    if arr.shape != ():
        raise DimensionError((), arr.shape, context="objective must return a scalar")
    return float(arr)


def _bounds(bounds: Any, n: int) -> tuple[Array, Array] | None:
    if bounds is None:
        return None
    try:
        lo, hi = bounds
        lb = np.broadcast_to(np.asarray(lo, dtype=np.float64), (n,)).copy()
        ub = np.broadcast_to(np.asarray(hi, dtype=np.float64), (n,)).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bounds must be (lower, upper), scalars or shape ({n},): {exc}") from exc
    if np.any(np.isnan(lb)) or np.any(np.isnan(ub)) or np.any(lb > ub):
        raise ValueError("bounds must not contain nan and need lower <= upper")
    return lb, ub


def _matrix(a: ArrayLike | None, b: ArrayLike | None, n: int, name: str) -> tuple[Any, Any]:
    if a is None and b is None:
        return None, None
    if a is None or b is None:
        raise ValueError(f"{name}: matrix and vector must be given together")
    am = np.asarray(a, dtype=np.float64)
    bv = np.asarray(b, dtype=np.float64)
    if am.ndim != 2 or am.shape[1] != n:
        raise DimensionError((am.shape[0] if am.ndim == 2 else 0, n), am.shape, context=name)
    if bv.shape != (am.shape[0],):
        raise DimensionError((am.shape[0],), bv.shape, context=name)
    if not (np.all(np.isfinite(am)) and np.all(np.isfinite(bv))):
        raise ValueError(f"{name} must be finite")
    return am, bv


def _violation(
    x: Array,
    bnd: tuple[Array, Array] | None,
    constraints: Sequence[Constraint],
    lin: tuple[Any, Any, Any, Any],
) -> tuple[float, str]:
    """Largest violation at ``x`` and a description of where it occurs."""
    worst, where = 0.0, ""

    def note(value: float, label: str) -> None:
        nonlocal worst, where
        if value > worst or np.isnan(value):
            worst, where = (float("inf") if np.isnan(value) else value), label

    if bnd is not None:
        note(float(np.max(bnd[0] - x)), "lower bound")
        note(float(np.max(x - bnd[1])), "upper bound")
    for k, c in enumerate(constraints):
        val = np.atleast_1d(np.asarray(c.fun(x), dtype=np.float64))
        v = np.max(-val) if c.kind == "ineq" else np.max(np.abs(val))
        note(float(v), f"{c.kind} constraint {k}")
    a_ub, b_ub, a_eq, b_eq = lin
    if a_ub is not None:
        note(float(np.max(a_ub @ x - b_ub)), "a_ub constraint")
    if a_eq is not None:
        note(float(np.max(np.abs(a_eq @ x - b_eq))), "a_eq constraint")
    return worst, where


def _auto_jac(fun: Callable[[Any], Any], x: Array) -> Array:
    out = fun(diff.variables(x))
    if isinstance(out, Gradient):
        return np.array(out.deriv, dtype=np.float64).reshape(-1, x.size)
    return np.zeros((np.asarray(out).size, x.size))


def _check_args(
    method: str,
    x0: ArrayLike | None,
    bounds: Any,
    constraints: Sequence[Constraint],
    tol: float,
    constraint_tol: float,
    max_iterations: int,
    linear: bool,
    rng: np.random.Generator | None,
    sigma0: float | None,
) -> None:
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    for name, value in (("tol", tol), ("constraint_tol", constraint_tol)):
        if not value > 0.0 or not np.isfinite(value):
            raise ValueError(f"{name} must be positive and finite")
    if isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if method == "cma-es":
        if not isinstance(rng, np.random.Generator):
            raise ValueError("cma-es needs rng, a numpy.random.Generator")
    elif rng is not None:
        raise ValueError("rng is only for method 'cma-es'")
    if sigma0 is not None and method != "cma-es":
        raise ValueError("sigma0 is only for method 'cma-es'")
    if sigma0 is not None and (not sigma0 > 0.0 or not np.isfinite(sigma0)):
        raise ValueError("sigma0 must be positive and finite")
    if method == "linprog":
        if x0 is not None:
            raise ValueError("linprog takes no x0; pass the cost vector as fun")
        if constraints:
            raise ValueError("linprog takes a_ub/b_ub/a_eq/b_eq, not nonlinear constraints")
        return
    if x0 is None:
        raise ValueError(f"{method} needs x0")
    if linear:
        raise ValueError("a_ub, b_ub, a_eq and b_eq are only for method 'linprog'")
    if constraints and method not in ("sqp", "cma-es"):
        raise ValueError(f"method {method!r} does not support constraints; use 'sqp' or 'cma-es'")
    if bounds is not None and method not in ("nelder-mead", "sqp", "cma-es"):
        raise ValueError(
            f"method {method!r} does not support bounds; use 'nelder-mead', 'sqp' or 'cma-es'"
        )


def minimize(
    fun: Callable[[Any], Any] | ArrayLike,
    x0: ArrayLike | None = None,
    *,
    method: Method = "bfgs",
    jac: Callable[[Array], ArrayLike] | None = None,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    constraints: Sequence[Constraint] = (),
    a_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    a_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    tol: float = 1e-8,
    constraint_tol: float = 1e-6,
    max_iterations: int = 1000,
    rng: np.random.Generator | None = None,
    sigma0: float | None = None,
) -> OptimizeResult:
    """Minimize an objective with one of the wrapped SciPy methods.

    Args:
        fun: Objective ``fun(x)`` returning a scalar, with ``x`` of shape ``(n,)``. For
            ``"linprog"`` it is the cost vector ``c`` instead, shape ``(n,)``. For gradient
            methods without ``jac`` it is called with seeded :class:`laskin.diff.Gradient`
            values, so write it with ``laskin`` operations.
        x0: Initial point, shape ``(n,)``. For ``"brent"`` it is the bracket ``(a, b)``
            with ``a != b``, from which Brent searches downhill. Not used by ``"linprog"``.
        method: ``"brent"`` (1-D), ``"nelder-mead"``, ``"bfgs"``, ``"sqp"`` (SLSQP) or
            ``"linprog"``.
        jac: Optional gradient ``jac(x)``, shape ``(n,)``, for ``"bfgs"`` and ``"sqp"``.
            Default: automatic differentiation of ``fun``.
        bounds: ``(lower, upper)``, each a scalar or shape ``(n,)``, with ``inf`` for no
            bound. Supported by ``"nelder-mead"``, ``"sqp"``, ``"cma-es"`` and ``"linprog"``.
            Default: unbounded, also for ``"linprog"``.
        constraints: Nonlinear :class:`Constraint` objects, for ``"sqp"`` and ``"cma-es"``. CMA-ES
            calls ``fun`` with plain arrays.
        a_ub: ``"linprog"`` only: rows of ``a_ub @ x <= b_ub``, shape ``(m, n)``.
        b_ub: Right-hand side of the inequalities, shape ``(m,)``.
        a_eq: ``"linprog"`` only: rows of ``a_eq @ x == b_eq``, shape ``(k, n)``.
        b_eq: Right-hand side of the equalities, shape ``(k,)``.
        tol: Convergence tolerance passed to the method (ignored by ``"linprog"``).
        constraint_tol: Absolute tolerance, in the units of each constraint and of ``x``,
            within which all constraints and bounds must hold for ``success``.
        max_iterations: Iteration limit passed to the method. For ``"cma-es"`` it is the
            number of generations.
        rng: ``"cma-es"`` only, and required there: the :class:`numpy.random.Generator`
            that supplies all random numbers. The same seed gives the same result.
        sigma0: ``"cma-es"`` only: initial step size. Default: 0.3 times the largest bound
            range when all bounds are finite, else 1.

    Returns:
        An :class:`OptimizeResult`. A method that stops without converging, or a point
        that violates a constraint by more than ``constraint_tol``, gives
        ``success=False`` and a ``reason``; it is not raised.

    Raises:
        ConvergenceError: If SciPy fails with a runtime error, for example when Brent finds
            no bracket. ``best_estimate`` is the last point evaluated.
        SingularMatrixError: If SciPy fails with a linear algebra error.
        DimensionError: If the objective is not scalar or a matrix shape disagrees.
        ValueError: If an argument is invalid or unsupported by ``method``.

    Example:
        >>> import laskin as lk
        >>> from laskin.optimize import minimize
        >>> res = minimize(lambda p: (p[0] - 1.0) ** 2 + lk.exp(p[1] ** 2), [0.0, 1.0])
        >>> bool(res.success and abs(res.x[0] - 1.0) < 1e-4)
        True

    Reference:
        Nocedal and Wright, Numerical Optimization, 2nd ed.; SciPy ``scipy.optimize``.
    """
    linear = any(v is not None for v in (a_ub, b_ub, a_eq, b_eq))
    _check_args(
        method, x0, bounds, constraints, tol, constraint_tol, max_iterations, linear, rng, sigma0
    )
    if method == "linprog":
        return _linprog(fun, bounds, (a_ub, b_ub, a_eq, b_eq), constraint_tol, max_iterations)
    if not callable(fun):
        raise ValueError("fun must be callable")
    start = np.array(x0, dtype=np.float64)
    if start.ndim != 1 or start.size == 0 or not np.all(np.isfinite(start)):
        raise ValueError("x0 must be a non-empty, finite 1-D array")
    if method == "brent" and (start.size != 2 or start[0] == start[1]):
        raise ValueError("brent needs x0 = (a, b) with a != b")
    n = 1 if method == "brent" else start.size
    bnd = _bounds(bounds, n)
    if method == "cma-es":
        assert rng is not None  # checked in _check_args
        limits = (tol, constraint_tol, max_iterations)
        return _cma_es(fun, start, bnd, constraints, limits, rng, sigma0)

    evaluations = 0
    last = start.copy()

    def counted(p: Any) -> Any:
        nonlocal evaluations
        evaluations += 1
        return fun(p)

    def objective(p: Array) -> float:
        nonlocal last
        last = np.array(p, dtype=np.float64)
        return _scalar(counted(p))

    def gradient(p: Array) -> Array:
        if jac is not None:
            return np.asarray(jac(p), dtype=np.float64)
        return diff.gradient(counted, p)

    kwargs: dict[str, Any] = {}
    if method in ("nelder-mead", "sqp") and bnd is not None:
        kwargs["bounds"] = _so.Bounds(bnd[0], bnd[1])
    if method == "sqp":
        kwargs["constraints"] = [
            {
                "type": c.kind,
                "fun": (lambda p, c=c: np.atleast_1d(np.asarray(c.fun(p), dtype=np.float64))),
                "jac": (
                    lambda p, c=c: np.atleast_2d(
                        np.asarray(c.jac(p) if c.jac is not None else _auto_jac(c.fun, p), float)
                    )
                ),
            }
            for c in constraints
        ]
    try:
        if method == "brent":
            res = _so.minimize_scalar(
                lambda t: objective(np.array([t])),
                bracket=(float(start[0]), float(start[1])),
                method="brent",
                tol=tol,
                options={"maxiter": max_iterations},
            )
        else:
            res = _so.minimize(
                objective,
                start,
                method={"nelder-mead": "Nelder-Mead", "bfgs": "BFGS", "sqp": "SLSQP"}[method],
                jac=gradient if method in _GRADIENT_METHODS else None,
                tol=tol,
                options={"maxiter": max_iterations},
                **kwargs,
            )
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError(f"SciPy {method} failed: {exc}") from exc
    except (ArithmeticError, RuntimeError) as exc:
        raise ConvergenceError(
            f"SciPy {method} failed: {exc}", best_estimate=last, iterations=evaluations
        ) from exc

    x = np.atleast_1d(np.asarray(res.x, dtype=np.float64))
    success, reason = bool(res.success), str(res.message)
    if success:
        success, reason = _recheck(x, bnd, constraints, (None,) * 4, constraint_tol, reason)
    return OptimizeResult(x, float(res.fun), success, reason, evaluations)


def _recheck(
    x: Array,
    bnd: tuple[Array, Array] | None,
    constraints: Sequence[Constraint],
    lin: tuple[Any, Any, Any, Any],
    tol: float,
    reason: str,
) -> tuple[bool, str]:
    if not np.all(np.isfinite(x)):
        return False, "solution is not finite"
    worst, where = _violation(x, bnd, constraints, lin)
    if worst > tol:
        return False, f"constraint violated: {where} by {worst:.3e} (tolerance {tol:.3e})"
    return True, reason


def _linprog(
    cost: Any,
    bounds: Any,
    lin_args: tuple[Any, Any, Any, Any],
    constraint_tol: float,
    max_iterations: int,
) -> OptimizeResult:
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)):
        raise ValueError("linprog needs a non-empty, finite 1-D cost vector as fun")
    n = c.size
    a_ub, b_ub = _matrix(lin_args[0], lin_args[1], n, "a_ub/b_ub")
    a_eq, b_eq = _matrix(lin_args[2], lin_args[3], n, "a_eq/b_eq")
    bnd = _bounds(bounds, n)
    pairs: list[tuple[float | None, float | None]] = (
        [(None, None)] * n
        if bnd is None
        else [
            (None if np.isneginf(lo) else float(lo), None if np.isposinf(hi) else float(hi))
            for lo, hi in zip(bnd[0], bnd[1], strict=True)
        ]
    )
    try:
        res = _so.linprog(
            c,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=pairs,
            method="highs",
            options={"maxiter": max_iterations},
        )
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError(f"SciPy linprog failed: {exc}") from exc
    except (ArithmeticError, RuntimeError) as exc:
        raise ConvergenceError(
            f"SciPy linprog failed: {exc}", best_estimate=np.full(n, np.nan), iterations=0
        ) from exc
    evaluations = int(getattr(res, "nit", 0))
    if res.x is None:
        return OptimizeResult(
            np.full(n, np.nan), float("nan"), False, str(res.message), evaluations
        )
    x = np.asarray(res.x, dtype=np.float64)
    success, reason = bool(res.success), str(res.message)
    if success:
        success, reason = _recheck(x, bnd, (), (a_ub, b_ub, a_eq, b_eq), constraint_tol, reason)
    return OptimizeResult(x, float(c @ x), success, reason, evaluations)


def _cma_es(
    fun: Callable[[Any], Any],
    start: Array,
    bnd: tuple[Array, Array] | None,
    constraints: Sequence[Constraint],
    limits: tuple[float, float, int],
    rng: np.random.Generator,
    sigma0: float | None,
) -> OptimizeResult:
    tol, constraint_tol, max_iterations = limits
    if bnd is not None and (np.any(start < bnd[0]) or np.any(start > bnd[1])):
        raise ValueError("x0 must lie inside the bounds")
    if sigma0 is None:
        sigma0 = 1.0
        if bnd is not None:
            spans = bnd[1] - bnd[0]
            if np.all(np.isfinite(spans)) and np.max(spans) > 0.0:
                sigma0 = 0.3 * float(np.max(spans))
    evaluations = 0
    no_linear: tuple[Any, Any, Any, Any] = (None, None, None, None)

    def objective(p: Array) -> float:
        nonlocal evaluations
        evaluations += 1
        return _scalar(fun(p))

    def violation(p: Array) -> float:
        return _violation(p, None, constraints, no_linear)[0]

    out = cma_es(objective, violation, start, sigma0, bnd, rng, tol, constraint_tol, max_iterations)
    success, reason = out.converged, out.reason
    if success:
        success, reason = _recheck(out.x, bnd, constraints, no_linear, constraint_tol, reason)
    elif np.all(np.isfinite(out.x)):
        worst, where = _violation(out.x, bnd, constraints, no_linear)
        if worst > constraint_tol:
            reason = f"{reason}; constraint violated: {where} by {worst:.3e}"
    return OptimizeResult(out.x, out.fun, success, reason, evaluations)
