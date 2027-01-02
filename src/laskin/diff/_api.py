"""Entry points for derivatives: ``variables``, ``gradient``, ``jacobian``, ``hessian``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.diff._gradient import Gradient
from laskin.diff._hessian import Hessian
from laskin.diff._taylor import Taylor
from laskin.errors import DimensionError

__all__ = ["gradient", "hessian", "jacobian", "variables"]

Array = NDArray[np.float64]


def _as_input(x: ArrayLike) -> Array:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("cannot seed derivatives for an empty array")
    return arr


@overload
def variables(x: ArrayLike, order: Literal[1] = 1) -> Gradient: ...


@overload
def variables(x: ArrayLike, order: Literal[2]) -> Hessian: ...


@overload
def variables(x: ArrayLike, order: int) -> Gradient | Hessian | Taylor: ...


def variables(x: ArrayLike, order: int = 1) -> Gradient | Hessian | Taylor:
    """Seed ``x`` as independent variables.

    Every element of ``x`` becomes one parameter. Parameters are numbered in flattened
    row-major (C) order, so ``deriv[..., k]`` is the derivative with respect to
    ``x.ravel()[k]``. The result has the shape of ``x`` and ``x.size`` parameters.

    Args:
        x: Point at which derivatives are taken, in the units of the function that uses it.
            Any non-empty shape.
        order: ``1`` for a :class:`Gradient`, ``2`` for a :class:`Hessian`.

    Returns:
        A ``Gradient`` (``order=1``) or ``Hessian`` (``order=2``) with identity first
        derivatives and zero second derivatives. Its ``deriv`` has shape ``x.shape + (x.size,)``.

    Raises:
        ValueError: If ``order`` is not 1 or 2, or ``x`` is empty.

    Example:
        >>> variables([1.0, 2.0]).deriv
        array([[1., 0.],
               [0., 1.]])

    Reference:
        Griewank and Walther, Evaluating Derivatives, 2nd ed., chapter 3 (forward mode).
    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be an integer >= 1, got {order!r}")
    arr = _as_input(x)
    if order >= 3:
        return Taylor.variables(arr, order)
    n = arr.size
    deriv = np.eye(n).reshape((*arr.shape, n))
    if order == 1:
        return Gradient(arr, deriv)
    return Hessian(arr, deriv, np.zeros((*arr.shape, n, n)))


def _evaluate(f: Callable[[Any], Any], x: ArrayLike, order: int) -> tuple[Any, int]:
    seeded = variables(x, order)
    return f(seeded), seeded.n


def _out_value(out: Any) -> Array:
    return np.asarray(out.value if isinstance(out, Gradient | Hessian) else out, dtype=np.float64)


def gradient(f: Callable[[Any], Any], x: ArrayLike) -> Array:
    """Gradient of a scalar function.

    Args:
        f: Function of one array argument returning a scalar (0-d) result.
        x: Point of evaluation, in the units of ``f``'s argument. Parameters follow the
            flattened order of :func:`variables`.

    Returns:
        Array of shape ``(n,)`` with ``n = x.size``, in units of ``f`` per unit of ``x``. A
        function that does not depend on ``x`` (plain output) gives zeros.

    Raises:
        DimensionError: If ``f`` does not return a scalar.

    Example:
        >>> import laskin as lk
        >>> gradient(lambda p: lk.dot(p, p), [1.0, 2.0])
        array([2., 4.])

    Reference:
        Griewank and Walther, Evaluating Derivatives, 2nd ed., section 3.1.
    """
    out, n = _evaluate(f, x, 1)
    value = _out_value(out)
    if value.shape != ():
        raise DimensionError((), value.shape, context="gradient requires a scalar output")
    if isinstance(out, Gradient):
        return np.array(out.deriv, dtype=np.float64)
    return np.zeros(n)


def jacobian(f: Callable[[Any], Any], x: ArrayLike) -> Array:
    """Jacobian of a vector function.

    Args:
        f: Function of one array argument returning a 1-D result of length ``m``.
        x: Point of evaluation, in the units of ``f``'s argument. Parameters follow the
            flattened order of :func:`variables`.

    Returns:
        Array of shape ``(m, n)`` with ``n = x.size``, in units of ``f`` per unit of ``x``. A
        function that does not depend on ``x`` (plain output) gives zeros.

    Raises:
        DimensionError: If ``f`` does not return a 1-D result. Use :func:`gradient`
            for scalar functions.

    Example:
        >>> import laskin as lk
        >>> jacobian(lambda p: lk.concat([p * 2.0, p[:1] * p[1:]]), [1.0, 3.0])
        array([[2., 0.],
               [0., 2.],
               [3., 1.]])

    Reference:
        Griewank and Walther, Evaluating Derivatives, 2nd ed., section 3.1.
    """
    out, n = _evaluate(f, x, 1)
    value = _out_value(out)
    if value.ndim != 1:
        raise DimensionError(
            (value.size,),
            value.shape,
            context="jacobian requires a 1-D output (use gradient for scalars)",
        )
    if isinstance(out, Gradient):
        return np.array(out.deriv, dtype=np.float64)
    return np.zeros((value.shape[0], n))


def hessian(f: Callable[[Any], Any], x: ArrayLike) -> Array:
    """Hessian of a scalar function.

    Args:
        f: Function of one array argument returning a scalar (0-d) result.
        x: Point of evaluation, in the units of ``f``'s argument. Parameters follow the
            flattened order of :func:`variables`.

    Returns:
        Symmetric array of shape ``(n, n)`` with ``n = x.size``, in units of ``f`` per unit of
        ``x`` squared. A function that does not depend on ``x``, or depends on it only
        linearly, gives zeros.

    Raises:
        DimensionError: If ``f`` does not return a scalar.

    Example:
        >>> import laskin as lk
        >>> hessian(lambda p: lk.dot(p, p), [1.0, 2.0])
        array([[2., 0.],
               [0., 2.]])

    Reference:
        Griewank and Walther, Evaluating Derivatives, 2nd ed., section 3.4.
    """
    out, n = _evaluate(f, x, 2)
    value = _out_value(out)
    if value.shape != ():
        raise DimensionError((), value.shape, context="hessian requires a scalar output")
    if isinstance(out, Hessian):
        return np.array(out.second, dtype=np.float64)
    return np.zeros((n, n))
