"""Operations that work on plain arrays and on derivative types.

A function written with these operations, or with NumPy ufuncs and the operators
``+ - * / ** @``, gives the same values for plain input and for derivative input
(Requirement 17.1).

Dispatch:

- Elementary functions call the NumPy ufunc directly. NumPy routes derivative types
  to their ``__array_ufunc__``, so plain input goes straight to NumPy and no
  derivative object is created (Requirement 17.2).
- ``dot`` uses ``np.matmul``, which dispatches the same way.
- ``norm`` and ``cross`` are built from operators, ufuncs, ``matmul`` and indexing, so
  any derivative type that supports those supports them.
- ``concat`` needs the derivative type to join its own storage. Each type in
  :data:`DERIVATIVE_TYPES` provides the classmethod ``_concatenate(parts, axis)``.

To add a derivative type: append it to
:data:`DERIVATIVE_TYPES` and give it ``_concatenate``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from laskin.diff import Gradient, Hessian, Taylor
from laskin.errors import DimensionError

__all__ = [
    "DERIVATIVE_TYPES",
    "absolute",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "atan2",
    "concat",
    "cos",
    "cosh",
    "cross",
    "dot",
    "exp",
    "log",
    "norm",
    "sin",
    "sinh",
    "sqrt",
    "square",
    "tan",
    "tanh",
]

#: Derivative types that the operations in this module accept.
DERIVATIVE_TYPES: tuple[type, ...] = (Gradient, Hessian, Taylor)


def _is_derivative(x: Any) -> bool:
    return isinstance(x, DERIVATIVE_TYPES)


def _shape(x: Any) -> tuple[int, ...]:
    return tuple(x.shape) if _is_derivative(x) else np.shape(x)


# ---------------------------------------------------------------- elementary
# name: (example argument, expected repr of float result, reference, unit note)
_UNARY_DOCS: dict[str, tuple[str, str, str, str]] = {
    "sin": ("0.0", "0.0", "DLMF section 4.14", "``x`` in radians; result dimensionless."),
    "cos": ("0.0", "1.0", "DLMF section 4.14", "``x`` in radians; result dimensionless."),
    "tan": ("0.0", "0.0", "DLMF section 4.14", "``x`` in radians; result dimensionless."),
    "arcsin": ("0.0", "0.0", "DLMF section 4.23", "``x`` dimensionless; result in radians."),
    "arccos": ("1.0", "0.0", "DLMF section 4.23", "``x`` dimensionless; result in radians."),
    "arctan": ("0.0", "0.0", "DLMF section 4.23", "``x`` dimensionless; result in radians."),
    "sinh": ("0.0", "0.0", "DLMF section 4.28", "``x`` and result dimensionless."),
    "cosh": ("0.0", "1.0", "DLMF section 4.28", "``x`` and result dimensionless."),
    "tanh": ("0.0", "0.0", "DLMF section 4.28", "``x`` and result dimensionless."),
    "arcsinh": ("0.0", "0.0", "DLMF section 4.37", "``x`` and result dimensionless."),
    "arccosh": ("1.0", "0.0", "DLMF section 4.37", "``x`` and result dimensionless."),
    "arctanh": ("0.0", "0.0", "DLMF section 4.37", "``x`` and result dimensionless."),
    "sqrt": ("4.0", "2.0", "DLMF section 4.2", "Result in the square root of the unit of ``x``."),
    "exp": ("0.0", "1.0", "DLMF section 4.2", "``x`` and result dimensionless."),
    "log": ("1.0", "0.0", "DLMF section 4.2", "``x`` and result dimensionless."),
    "square": ("3.0", "9.0", "NumPy ``square``", "Result in the square of the unit of ``x``."),
    "absolute": ("-2.0", "2.0", "NumPy ``absolute``", "Result in the unit of ``x``."),
}


def _unary(ufunc: np.ufunc, name: str) -> Callable[[Any], Any]:
    def fn(x: Any) -> Any:
        return ufunc(x)

    arg, out, ref, unit = _UNARY_DOCS[name]
    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = f"""Elementwise ``numpy.{ufunc.__name__}`` for plain and derivative input.

Args:
    x: Scalar or array of any shape, plain or derivative type. {unit}

Returns:
    Result with the shape and kind (plain, ``Gradient``, ``Hessian`` or ``Taylor``) of ``x``.

Raises:
    Nothing is raised. Input outside the domain gives NaN or inf with a NumPy
    ``RuntimeWarning``, as in NumPy.

Example:
    >>> import laskin as lk
    >>> float(lk.{name}({arg}))
    {out}

Reference:
    {ref}.
"""
    return fn


sin = _unary(np.sin, "sin")
cos = _unary(np.cos, "cos")
tan = _unary(np.tan, "tan")
arcsin = _unary(np.arcsin, "arcsin")
arccos = _unary(np.arccos, "arccos")
arctan = _unary(np.arctan, "arctan")
sinh = _unary(np.sinh, "sinh")
cosh = _unary(np.cosh, "cosh")
tanh = _unary(np.tanh, "tanh")
arcsinh = _unary(np.arcsinh, "arcsinh")
arccosh = _unary(np.arccosh, "arccosh")
arctanh = _unary(np.arctanh, "arctanh")
sqrt = _unary(np.sqrt, "sqrt")
exp = _unary(np.exp, "exp")
log = _unary(np.log, "log")
square = _unary(np.square, "square")
absolute = _unary(np.absolute, "absolute")


def arctan2(y: Any, x: Any) -> Any:
    """Elementwise four-quadrant arctangent of ``y / x``. Accepts plain input and derivative types.

    Args:
        y: Ordinate (any unit, same unit as ``x``). Scalar or array, plain or derivative type.
        x: Abscissa. Broadcast against ``y``.

    Returns:
        Angle in radians in ``[-pi, pi]``, with the broadcast shape of ``y`` and ``x``.

    Raises:
        Nothing for valid input. ``arctan2(0, 0)`` is 0 with a zero derivative as in NumPy.

    Example:
        >>> import laskin as lk
        >>> round(float(lk.arctan2(1.0, 1.0)), 6)
        0.785398

    Reference:
        NumPy ``arctan2``; DLMF section 4.24 (inverse trigonometric functions).
    """
    return np.arctan2(y, x)


atan2 = arctan2


# --------------------------------------------------------------------- norm
def norm(x: Any, axis: int | None = None) -> Any:
    """Euclidean norm.

    Args:
        x: Plain array or derivative type, any shape and unit.
        axis: ``None`` for the norm of all elements, or the last axis (``-1``).

    Returns:
        The norm in the unit of ``x``, of the same kind as ``x``. Shape ``()`` for
        ``axis=None``, otherwise the shape of ``x`` without its last axis. The derivative is
        not finite at ``x = 0``, as for ``sqrt`` at 0.

    Raises:
        ValueError: If ``axis`` is neither ``None`` nor the last axis.

    Example:
        >>> import laskin as lk
        >>> float(lk.norm([3.0, 4.0]))
        5.0

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 2.2.
    """
    if not _is_derivative(x):
        x = np.asarray(x, dtype=np.float64)
    ndim = len(_shape(x))
    if axis is not None and axis not in (-1, ndim - 1):
        raise ValueError(f"norm supports axis=None or the last axis, got axis={axis}")
    if not _is_derivative(x):
        return np.linalg.norm(x.reshape(-1) if axis is None else x, axis=axis)
    if axis is None:
        x = x.reshape(-1)
    return np.sqrt((x * x) @ np.ones(_shape(x)[-1]))


# ---------------------------------------------------------------------- dot
def dot(a: Any, b: Any) -> Any:
    """Matrix product of 1-D and 2-D operands (same as ``a @ b``).

    Args:
        a: Array of shape ``(n,)`` or ``(m, n)``. Plain or derivative type.
        b: Array of shape ``(n,)`` or ``(n, p)``. Plain or derivative type.

    Returns:
        Scalar for two vectors, otherwise shape ``(m,)``, ``(p,)`` or ``(m, p)``. The unit is
        the product of the units of ``a`` and ``b``.

    Raises:
        ValueError: If an operand is not 1-D or 2-D.
        DimensionError: If the inner dimensions differ.

    Example:
        >>> import laskin as lk
        >>> float(lk.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
        32.0

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 1.1.
    """
    sa, sb = _shape(a), _shape(b)
    if not (1 <= len(sa) <= 2 and 1 <= len(sb) <= 2):
        raise ValueError(f"dot supports 1-D and 2-D operands, got shapes {sa} and {sb}")
    inner_b = sb[0]
    if sa[-1] != inner_b:
        raise DimensionError((*sa[:-1], inner_b), sa, context="dot")
    return np.matmul(a, b)


# -------------------------------------------------------------------- cross
def cross(a: Any, b: Any) -> Any:
    """Cross product of two 3-vectors.

    Args:
        a: Vector of shape ``(3,)``. Plain or derivative type.
        b: Vector of shape ``(3,)``. Plain or derivative type.

    Returns:
        Vector of shape ``(3,)``, perpendicular to both inputs, in the product of their units.

    Raises:
        DimensionError: If an operand does not have shape ``(3,)``.

    Example:
        >>> import laskin as lk
        >>> lk.cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        array([0., 0., 1.])

    Reference:
        Vallado, Fundamentals of Astrodynamics and Applications, 4th ed., appendix C.
    """
    for v in (a, b):
        if _shape(v) != (3,):
            raise DimensionError((3,), _shape(v), context="cross")
    if not (_is_derivative(a) or _is_derivative(b)):
        return np.cross(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return concat(
        [
            a[1:2] * b[2:3] - a[2:3] * b[1:2],
            a[2:3] * b[0:1] - a[0:1] * b[2:3],
            a[0:1] * b[1:2] - a[1:2] * b[0:1],
        ]
    )


# ------------------------------------------------------------------- concat
def concat(parts: Sequence[ArrayLike | Any], axis: int = 0) -> Any:
    """Join arrays along an existing axis, like ``numpy.concatenate``.

    Plain parts are constants when mixed with derivative parts. Use this instead of
    ``np.concatenate``, which raises ``TypeError`` for derivative types.

    Args:
        parts: Non-empty sequence of arrays with at least one dimension. Shapes must agree
            except along ``axis``. Plain or one derivative type.
        axis: Existing axis to join along.

    Returns:
        Array whose length along ``axis`` is the sum of the parts. Same kind as the
        derivative parts, or plain if there are none.

    Raises:
        ValueError: If ``parts`` is empty or a part is 0-D.
        DimensionError: If the shapes differ outside ``axis``.
        TypeError: If the parts use more than one derivative type.

    Example:
        >>> import laskin as lk
        >>> lk.concat([[1.0, 2.0], [3.0]])
        array([1., 2., 3.])

    Reference:
        NumPy ``concatenate``.
    """
    if len(parts) == 0:
        raise ValueError("concat needs at least one array")
    shapes = [_shape(p) for p in parts]
    ndim = len(shapes[0])
    if ndim == 0:
        raise ValueError("concat needs arrays with at least one dimension")
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of range for {ndim}-D arrays")
    ax = axis % ndim
    ref = shapes[0]
    for s in shapes[1:]:
        if len(s) != ndim or s[:ax] != ref[:ax] or s[ax + 1 :] != ref[ax + 1 :]:
            raise DimensionError(ref, s, context="concat")
    kinds = {type(p) for p in parts if _is_derivative(p)}
    if not kinds:
        return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts], axis=ax)
    if len(kinds) > 1:
        names = ", ".join(sorted(k.__name__ for k in kinds))
        raise TypeError(f"cannot concatenate different derivative types: {names}")
    kind: Any = next(iter(kinds))
    return kind._concatenate(parts, ax)
