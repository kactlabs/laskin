"""Shared argument handling for the SciPy-backed special functions."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from laskin.diff import Gradient, Hessian

ArrayLike = npt.ArrayLike
Real = float | npt.NDArray[np.float64]


DERIVATIVE_TYPES = (Gradient, Hessian)


def reject_derivative_types(name: str, *args: object) -> None:
    """Raise ``TypeError`` if an argument is a derivative type (not supported by ``name``)."""
    for a in args:
        if isinstance(a, DERIVATIVE_TYPES):
            raise TypeError(
                f"{name}: {type(a).__name__} input is not supported, because the derivative "
                "would be dropped. Supported: gamma, gammaln, erf, erfc, erfinv, erfcinv, "
                "assoc_legendre_p and assoc_legendre_pnorm (derivative type in x only)."
            )


def _prepare(name: str, args: tuple[ArrayLike, ...]) -> list[npt.NDArray[np.float64]]:
    reject_derivative_types(name, *args)
    arrays = [np.asarray(a, dtype=np.float64) for a in args]
    if any(bool(np.isnan(a).any()) for a in arrays):
        raise ValueError(f"{name}: arguments must not contain NaN")
    return list(np.broadcast_arrays(*arrays))


def _check(name: str, inputs: list[npt.NDArray[np.float64]], out: npt.NDArray[np.float64]) -> None:
    finite = np.ones(out.shape, dtype=bool)
    for a in inputs:
        finite &= np.isfinite(a)
    bad = finite & ~np.isfinite(out)
    if bool(bad.any()):
        raise ValueError(
            f"{name}: argument outside the domain, at a pole or singularity, "
            "or the result overflows"
        )


def _unwrap(out: npt.NDArray[np.float64]) -> Real:
    return float(out) if out.ndim == 0 else out


def apply(name: str, func: Callable[..., Any], *args: ArrayLike) -> Real:
    """Broadcast ``args``, call ``func`` and reject NaN inputs and non-finite results.

    A non-finite result from finite inputs means a domain error, a pole or an overflow, and
    raises ``ValueError`` instead of returning NaN or infinity silently.
    """
    inputs = _prepare(name, args)
    with np.errstate(all="ignore"):
        out = np.asarray(func(*inputs), dtype=np.float64)
    _check(name, inputs, out)
    return _unwrap(out)


def apply_multi(
    name: str, func: Callable[..., Any], *args: ArrayLike
) -> tuple[Real, ...]:
    """Like :func:`apply` for a SciPy function that returns a tuple of arrays."""
    inputs = _prepare(name, args)
    with np.errstate(all="ignore"):
        outs = [np.asarray(o, dtype=np.float64) for o in func(*inputs)]
    for out in outs:
        _check(name, inputs, out)
    return tuple(_unwrap(o) for o in outs)


def apply_differentiable(name: str, func: Callable[..., Any], x: Any) -> Any:
    """Like :func:`apply` for a one-argument SciPy ufunc that has a derivative rule.

    Plain input takes the :func:`apply` path and creates no derivative object. A
    ``Gradient`` or ``Hessian`` is checked as plain values first (a pole or overflow raises
    ``ValueError``), then ``func`` is called on it, and NumPy dispatches to the rule in
    :data:`laskin.diff._rules.RULES`.
    """
    if isinstance(x, DERIVATIVE_TYPES):
        apply(name, func, x.value)
        with np.errstate(all="ignore"):
            return func(x)
    return apply(name, func, x)
