"""``solve``, ``inv`` and ``det`` for plain arrays and derivative types.

These are the only :mod:`laskin.linalg` functions that accept
:class:`~laskin.diff.Gradient` and :class:`~laskin.diff.Hessian`. For derivative
types the value matrix ``A`` is factorized once (LU with partial pivoting) and the
factorization is reused for every derivative. From ``A x = b``:

.. code-block:: text

    dx_k    = A^-1 (db_k - dA_k x)
    dx_kl   = A^-1 (db_kl - dA_kl x - dA_k dx_l - dA_l dx_k)

and for the determinant, with ``M_k = A^-1 dA_k``:

.. code-block:: text

    d det_k  = det tr(M_k)
    d det_kl = det (tr(M_k) tr(M_l) + tr(A^-1 dA_kl) - tr(M_l M_k))

Plain input returns plain NumPy arrays and never creates derivative objects.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.linalg as sla
from numpy.typing import ArrayLike, NDArray

from laskin.diff import Gradient, Hessian
from laskin.errors import DimensionError, SingularMatrixError

__all__ = ["det", "inv", "solve"]

Array = NDArray[Any]
_LU = tuple[Array, Array]


class _Operand:
    """A validated operand: value plus optional first and second derivatives."""

    __slots__ = ("deriv", "order", "second", "value")

    def __init__(self, x: Any, name: str) -> None:
        self.deriv: Array | None = None
        self.second: Array | None = None
        if isinstance(x, Hessian):
            self.order = 2
            self.value, self.deriv, self.second = x.value, x.deriv, x.second
        elif isinstance(x, Gradient):
            self.order = 1
            self.value, self.deriv = x.value, x.deriv
        else:
            self.order = 0
            arr = np.asarray(x)
            if arr.dtype.kind not in "fc":
                arr = arr.astype(np.float64)
            self.value = arr
        if not np.all(np.isfinite(self.value)):
            raise ValueError(f"{name}: contains non-finite values")

    @property
    def n(self) -> int | None:
        return None if self.deriv is None else int(self.deriv.shape[-1])


def _order_and_n(*ops: _Operand, context: str) -> tuple[int, int]:
    """Common derivative order and parameter count of the operands."""
    orders = {o.order for o in ops if o.order}
    if len(orders) > 1:
        raise TypeError(f"{context}: cannot combine Gradient and Hessian operands")
    counts = {o.n for o in ops if o.n is not None}
    if len(counts) > 1:
        ns = sorted(c for c in counts if c is not None)
        raise DimensionError((ns[0],), (ns[1],), context=f"{context}: parameter counts differ")
    order = orders.pop() if orders else 0
    n = counts.pop() if counts else 0
    return order, 0 if n is None else n


def _check_real(ops: tuple[_Operand, ...], order: int, context: str) -> None:
    if order and any(o.value.dtype.kind == "c" for o in ops):
        raise TypeError(f"{context}: derivative types require real operands")


def _check_square(a: Array, context: str) -> int:
    if a.ndim != 2:
        raise DimensionError((-1, -1), a.shape, context=context)
    if a.shape[0] != a.shape[1]:
        raise DimensionError((a.shape[0], a.shape[0]), a.shape, context=context)
    if a.shape[0] == 0:
        raise DimensionError((1, 1), a.shape, context=context)
    return int(a.shape[0])


def _factor(a: Array, context: str) -> _LU:
    """LU-factorize ``a`` once. Raise ``SingularMatrixError`` if numerically singular."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sla.LinAlgWarning)
        try:
            lu, piv = sla.lu_factor(a, check_finite=False)
        except np.linalg.LinAlgError as exc:
            raise SingularMatrixError(f"{context}: matrix is singular ({exc})") from exc
    if np.any(np.diag(lu) == 0):
        raise SingularMatrixError(f"{context}: matrix is singular (zero pivot)")
    gecon = sla.lapack.zgecon if lu.dtype.kind == "c" else sla.lapack.dgecon
    rcond, info = gecon(lu, float(np.linalg.norm(a, 1)), norm="1")
    if info != 0 or not float(rcond) >= float(np.finfo(np.float64).eps):
        raise SingularMatrixError(
            f"{context}: matrix is singular to working precision (rcond={float(rcond):.3g})"
        )
    return lu, piv


def _back(lu: _LU, rhs: Array) -> Array:
    """Solve with the stored factorization; ``rhs`` has shape ``(m, k)``."""
    return np.asarray(sla.lu_solve(lu, rhs, check_finite=False))


def solve(a: Any, b: Any) -> Any:
    """Solve ``a @ x = b`` for ``x``.

    Args:
        a: Square matrix of shape ``(m, m)``. Plain array, ``Gradient`` or ``Hessian``.
        b: Right-hand side of shape ``(m,)`` or ``(m, r)``. Plain array, or the same
            derivative type as ``a``. The unit of ``x`` is the unit of ``b`` over that of ``a``.

    Returns:
        ``x`` with the shape of ``b``. A plain NumPy array when both inputs are plain,
        otherwise a ``Gradient`` or ``Hessian`` with correct derivatives with respect
        to the parameters of the inputs. The matrix is factorized once.

    Raises:
        SingularMatrixError: If ``a`` is singular to working precision.
        DimensionError: If the shapes do not match, or ``a`` and ``b`` carry different
            numbers of parameters.
        TypeError: If a ``Gradient`` is combined with a ``Hessian``, or a derivative
            type is combined with complex values.
        ValueError: If an input contains non-finite values.

    Example:
        >>> solve([[2.0, 0.0], [0.0, 4.0]], [2.0, 4.0])
        array([1., 1.])

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 3.2. Derivative rules:
        Giles, An extended collection of matrix derivative results, 2008.
    """
    oa, ob = _Operand(a, "solve a"), _Operand(b, "solve b")
    order, n = _order_and_n(oa, ob, context="solve")
    _check_real((oa, ob), order, "solve")
    m = _check_square(oa.value, "solve a")
    bv = ob.value
    if bv.ndim not in (1, 2) or bv.shape[0] != m:
        raise DimensionError((m,), bv.shape, context="solve b")
    lu = _factor(oa.value, "solve")
    r = 1 if bv.ndim == 1 else bv.shape[1]
    x = _back(lu, bv.reshape(m, r)).reshape(bv.shape)
    if order == 0:
        return x
    x2 = x.reshape(m, r)
    ad, bd, a2, b2 = oa.deriv, ob.deriv, oa.second, ob.second
    rhs = np.zeros((m, r, n))
    if bd is not None:
        rhs += bd.reshape(m, r, n)
    if ad is not None:
        rhs -= np.einsum("ijk,jr->irk", ad, x2)
    xd = _back(lu, rhs.reshape(m, r * n)).reshape(m, r, n)
    if order == 1:
        return Gradient(x, xd.reshape((*x.shape, n)))
    rhs2 = np.zeros((m, r, n, n))
    if b2 is not None:
        rhs2 += b2.reshape(m, r, n, n)
    if a2 is not None:
        rhs2 -= np.einsum("ijkl,jr->irkl", a2, x2)
    if ad is not None:
        cross = np.einsum("ijk,jrl->irkl", ad, xd)
        rhs2 -= cross + cross.swapaxes(2, 3)
    xs = _back(lu, rhs2.reshape(m, r * n * n)).reshape(m, r, n, n)
    return Hessian(x, xd.reshape((*x.shape, n)), xs.reshape((*x.shape, n, n)))


def inv(a: Any) -> Any:
    """Inverse of a square matrix.

    Args:
        a: Square matrix of shape ``(n, n)``. Plain array, ``Gradient`` or ``Hessian``.

    Returns:
        ``a^-1`` of shape ``(n, n)``, in the reciprocal unit of ``a``. A plain array for plain
        input, otherwise the same derivative type as ``a``.

    Raises:
        SingularMatrixError: If ``a`` is singular to working precision.
        DimensionError: If ``a`` is not a non-empty square matrix.
        TypeError: If a derivative type is combined with complex values.
        ValueError: If ``a`` contains non-finite values.

    Example:
        >>> inv([[2.0, 0.0], [0.0, 4.0]])
        array([[0.5 , 0.  ],
               [0.  , 0.25]])

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 3.2. Derivative rules:
        Giles, An extended collection of matrix derivative results, 2008.
    """
    m = _check_square(_Operand(a, "inv").value, "inv")
    try:
        return solve(a, np.eye(m))
    except SingularMatrixError as exc:
        raise SingularMatrixError(str(exc).replace("solve:", "inv:", 1)) from exc


def _lu_det(lu: Array, piv: Array) -> Any:
    """Determinant from a packed LU factorization and its pivot indices."""
    swaps = int(np.count_nonzero(piv != np.arange(piv.shape[0])))
    value = np.prod(np.diag(lu)) * (-1.0 if swaps % 2 else 1.0)
    return value.item() if isinstance(value, np.generic) else value


def det(a: ArrayLike | Gradient | Hessian) -> Any:
    """Determinant of a square matrix.

    Args:
        a: Square matrix of shape ``(n, n)``. Plain array, ``Gradient`` or ``Hessian``.

    Returns:
        A float (or complex) for plain input, otherwise a 0-d ``Gradient`` or
        ``Hessian``. The unit is the unit of ``a`` to the power ``n``. A singular plain
        matrix gives a determinant of zero or rounding size.

    Raises:
        SingularMatrixError: For derivative input that is singular to working
            precision, where the derivative rule needs ``a^-1``.
        DimensionError: If ``a`` is not a non-empty square matrix.
        TypeError: If a derivative type is combined with complex values.
        ValueError: If ``a`` contains non-finite values.

    Example:
        >>> det([[2.0, 0.0], [0.0, 4.0]])
        8.0

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 3.2. Derivative rules:
        Giles, An extended collection of matrix derivative results, 2008.
    """
    oa = _Operand(a, "det a")
    _check_real((oa,), oa.order, "det")
    m = _check_square(oa.value, "det")
    if oa.order == 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sla.LinAlgWarning)
            packed, piv = sla.lu_factor(oa.value, check_finite=False)
        return _lu_det(packed, piv)
    n = int(oa.n or 0)
    lu = _factor(oa.value, "det")
    value_f = float(_lu_det(*lu))
    assert oa.deriv is not None
    mk = _back(lu, oa.deriv.reshape(m, m * n)).reshape(m, m, n)  # A^-1 dA_k
    tr = np.einsum("iik->k", mk)
    grad = value_f * tr
    if oa.order == 1:
        return Gradient(value_f, grad)
    assert oa.second is not None
    ms = _back(lu, oa.second.reshape(m, m * n * n)).reshape(m, m, n, n)
    tr2 = np.einsum("iikl->kl", ms)
    tt = np.einsum("ijl,jik->kl", mk, mk)
    second = value_f * (np.outer(tr, tr) + tr2 - tt)
    return Hessian(value_f, grad, second)
