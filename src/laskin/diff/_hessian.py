"""Second-order derivative type."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.diff._rules import ALL_RULES, COMPARISONS, Rule
from laskin.errors import DimensionError

__all__ = ["Hessian"]

Array = NDArray[np.float64]

_UNSUPPORTED_HINT = (
    "Hessian supports NumPy ufuncs and the operators + - * / ** @ only. "
    "Use the laskin operations (lk.concat, lk.norm, lk.dot, lk.cross) for other functions."
)


class Hessian:
    """An array that carries its first and second derivatives.

    A ``Hessian`` of shape ``S`` with ``n`` parameters stores ``value`` with shape ``S``,
    ``deriv`` with shape ``S + (n,)`` and ``second`` with shape ``S + (n, n)``.
    ``deriv[..., k]`` is the derivative with respect to parameter ``k`` and
    ``second[..., k, l]`` the second derivative with respect to parameters ``k`` and
    ``l``. ``second`` is symmetric in its last two axes.

    It supports the same operations as :class:`~laskin.diff.Gradient`: indexing and
    slicing, broadcasting, the operators ``+ - * / ** @``, comparisons (on values
    only), and the NumPy ufuncs listed in :data:`laskin.diff._rules.ALL_RULES`. A plain
    array or scalar combined with a ``Hessian`` is a constant. Other NumPy functions
    raise :class:`TypeError`, and so does combining a ``Hessian`` with a
    :class:`~laskin.diff.Gradient`.

    Where a derivative is undefined (for example ``sqrt`` at 0) it is non-finite and
    the value stays correct.

    Args:
        value: Values, shape ``S``.
        deriv: First derivatives, shape ``S + (n,)``.
        second: Second derivatives, shape ``S + (n, n)``.

    Raises:
        DimensionError: If the shapes of ``deriv`` or ``second`` do not match ``value``.

    Example:
        >>> x = Hessian(2.0, [1.0], [[0.0]])
        >>> (x * x * x).second
        array([[12.]])
    """

    __slots__ = ("deriv", "second", "value")
    __array_priority__ = 1000.0

    value: Array
    deriv: Array
    second: Array

    def __init__(self, value: ArrayLike, deriv: ArrayLike, second: ArrayLike) -> None:
        v = np.asarray(value, dtype=np.float64)
        d = np.asarray(deriv, dtype=np.float64)
        s = np.asarray(second, dtype=np.float64)
        if d.ndim == 0 or d.shape[:-1] != v.shape:
            raise DimensionError(
                (*v.shape, d.shape[-1] if d.ndim else 0),
                d.shape,
                context="Hessian deriv must have shape value.shape + (n,)",
            )
        n = d.shape[-1]
        if s.shape != (*v.shape, n, n):
            raise DimensionError(
                (*v.shape, n, n),
                s.shape,
                context="Hessian second must have shape value.shape + (n, n)",
            )
        self.value = v
        self.deriv = d
        self.second = s

    # --------------------------------------------------- laskin._ops protocol
    @classmethod
    def _concatenate(cls, parts: Sequence[Any], axis: int) -> Hessian:
        """Join ``parts`` (Hessians and plain arrays, all ``ndim >= 1``) along ``axis``.

        Plain parts are constants. The caller has checked the shapes. This is the hook
        that :func:`laskin.concat` calls.
        """
        ops = [_split(p) for p in parts]
        n = _common_n(ops)
        ax = axis if axis >= 0 else axis + ops[0][0].ndim
        values = [v for v, _, _ in ops]
        derivs = [np.zeros((*v.shape, n)) if d is None else d for v, d, _ in ops]
        seconds = [np.zeros((*v.shape, n, n)) if s is None else s for v, _, s in ops]
        return Hessian(
            np.concatenate(values, axis=ax),
            np.concatenate(derivs, axis=ax),
            np.concatenate(seconds, axis=ax),
        )

    # ------------------------------------------------------------------ shape
    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the value."""
        return self.value.shape

    @property
    def ndim(self) -> int:
        """Number of dimensions of the value."""
        return self.value.ndim

    @property
    def size(self) -> int:
        """Number of elements of the value."""
        return self.value.size

    @property
    def n(self) -> int:
        """Number of parameters."""
        return int(self.deriv.shape[-1])

    @property
    def jacobian(self) -> Array:
        """Alias of :attr:`deriv`."""
        return self.deriv

    @property
    def T(self) -> Hessian:  # noqa: N802
        """Transpose of the value axes. The parameter axes stay last."""
        nd = self.value.ndim
        axes = tuple(range(nd - 1, -1, -1))
        return Hessian(
            self.value.T,
            self.deriv.transpose((*axes, nd)),
            self.second.transpose((*axes, nd, nd + 1)),
        )

    def reshape(self, *shape: int | tuple[int, ...]) -> Hessian:
        """Reshape the value axes. The parameter axes are kept."""
        new = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        v = self.value.reshape(cast("tuple[int, ...]", new))
        n = self.n
        return Hessian(
            v,
            self.deriv.reshape((*v.shape, n)),
            self.second.reshape((*v.shape, n, n)),
        )

    def __len__(self) -> int:
        if self.value.ndim == 0:
            raise TypeError("len() of a 0-d Hessian")
        return int(self.value.shape[0])

    def __iter__(self) -> Iterator[Hessian]:
        if self.value.ndim == 0:
            raise TypeError("iteration over a 0-d Hessian")
        return (self[i] for i in range(self.value.shape[0]))

    def __repr__(self) -> str:
        return f"Hessian(value={self.value!r}, deriv={self.deriv!r}, second={self.second!r})"

    # --------------------------------------------------------------- indexing
    def __getitem__(self, index: Any) -> Hessian:
        idx = index if isinstance(index, tuple) else (index,)
        value = np.asarray(self.value[idx])
        deriv = np.asarray(self.deriv[(*idx, slice(None))])
        second = np.asarray(self.second[(*idx, slice(None), slice(None))])
        return Hessian(value, deriv, second)

    # ----------------------------------------------------- numpy integration
    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        raise TypeError(
            "a Hessian cannot be converted to a NumPy array without losing derivatives; "
            "use .value, .deriv or .second explicitly"
        )

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: Any,
        kwargs: Any,
    ) -> Any:
        name = getattr(func, "__name__", repr(func))
        raise TypeError(f"numpy.{name} is not supported for Hessian. {_UNSUPPORTED_HINT}")

    def __array_ufunc__(
        self,
        ufunc: np.ufunc,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc is np.matmul:
            return _matmul(*inputs)
        if ufunc in COMPARISONS:
            return ufunc(*(x.value if isinstance(x, Hessian) else x for x in inputs))
        rule = ALL_RULES.get(ufunc)
        if rule is None or rule.nin != len(inputs):
            return NotImplemented
        return _apply_rule(rule, inputs)

    # -------------------------------------------------------------- operators
    def __add__(self, other: Any) -> Hessian:
        return _call(np.add, self, other)

    def __radd__(self, other: Any) -> Hessian:
        return _call(np.add, other, self)

    def __sub__(self, other: Any) -> Hessian:
        return _call(np.subtract, self, other)

    def __rsub__(self, other: Any) -> Hessian:
        return _call(np.subtract, other, self)

    def __mul__(self, other: Any) -> Hessian:
        return _call(np.multiply, self, other)

    def __rmul__(self, other: Any) -> Hessian:
        return _call(np.multiply, other, self)

    def __truediv__(self, other: Any) -> Hessian:
        return _call(np.true_divide, self, other)

    def __rtruediv__(self, other: Any) -> Hessian:
        return _call(np.true_divide, other, self)

    def __pow__(self, other: Any) -> Hessian:
        return _call(np.power, self, other)

    def __rpow__(self, other: Any) -> Hessian:
        return _call(np.power, other, self)

    def __matmul__(self, other: Any) -> Hessian:
        return _call(np.matmul, self, other)

    def __rmatmul__(self, other: Any) -> Hessian:
        return _call(np.matmul, other, self)

    def __neg__(self) -> Hessian:
        return _call(np.negative, self)

    def __pos__(self) -> Hessian:
        return _call(np.positive, self)

    def __abs__(self) -> Hessian:
        return _call(np.absolute, self)

    # ------------------------------------------------- comparisons (values only)
    def __lt__(self, other: Any) -> NDArray[np.bool_]:
        return _cmp(np.less, self, other)

    def __le__(self, other: Any) -> NDArray[np.bool_]:
        return _cmp(np.less_equal, self, other)

    def __gt__(self, other: Any) -> NDArray[np.bool_]:
        return _cmp(np.greater, self, other)

    def __ge__(self, other: Any) -> NDArray[np.bool_]:
        return _cmp(np.greater_equal, self, other)

    def __eq__(self, other: object) -> NDArray[np.bool_]:  # type: ignore[override]
        return _cmp(np.equal, self, other)

    def __ne__(self, other: object) -> NDArray[np.bool_]:  # type: ignore[override]
        return _cmp(np.not_equal, self, other)

    __hash__ = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Implementation helpers
# ---------------------------------------------------------------------------

_Operand = tuple[Array, "Array | None", "Array | None"]


def _call(ufunc: np.ufunc, *args: Any) -> Hessian:
    return cast("Hessian", ufunc(*args))


def _cmp(ufunc: np.ufunc, a: Any, b: Any) -> NDArray[np.bool_]:
    return cast("NDArray[np.bool_]", ufunc(a, b))


def _split(x: Any) -> _Operand:
    if isinstance(x, Hessian):
        return x.value, x.deriv, x.second
    # Any other derivative type (for example Gradient) raises TypeError here.
    return np.asarray(x, dtype=np.float64), None, None


def _common_n(ops: list[_Operand]) -> int:
    n: int | None = None
    for _, d, _ in ops:
        if d is None:
            continue
        m = int(d.shape[-1])
        if n is None:
            n = m
        elif m != n:
            raise DimensionError((n,), (m,), context="Hessian parameter count")
    assert n is not None  # at least one operand is a Hessian
    return n


def _finish(value: Array, deriv: Array, second: Array, n: int) -> Hessian:
    if deriv.shape != (*value.shape, n):
        deriv = np.broadcast_to(deriv, (*value.shape, n)).copy()
    if second.shape != (*value.shape, n, n):
        second = np.broadcast_to(second, (*value.shape, n, n)).copy()
    return Hessian(value, deriv, second)


def _apply_rule(rule: Rule, inputs: tuple[Any, ...]) -> Hessian:
    """Chain rule: ``d_k y = Σ_i f_i d_k x_i`` and
    ``d_kl y = Σ_i f_i d_kl x_i + Σ_ij f_ij d_k x_i d_l x_j``."""
    assert rule.second is not None
    ops = [_split(x) for x in inputs]
    n = _common_n(ops)
    vals = [v for v, _, _ in ops]
    y = np.asarray(rule.value(*vals), dtype=np.float64)
    deriv: Array | None = None
    second: Array | None = None
    # Derivative arithmetic may overflow or divide by zero at singular points. The
    # result is then non-finite by design (Requirement 2.4), so do not warn.
    with np.errstate(all="ignore"):
        for i, (_, di, si) in enumerate(ops):
            if di is None or si is None:  # constant argument: no partial needed
                continue
            p = np.asarray(rule.first[i](*vals, y), dtype=np.float64)
            t1 = p[..., None] * di
            t2 = p[..., None, None] * si
            deriv = t1 if deriv is None else deriv + t1
            second = t2 if second is None else second + t2
            for j, (_, dj, _) in enumerate(ops):
                if dj is None:
                    continue
                q = np.asarray(rule.second[i][j](*vals, y), dtype=np.float64)
                second = second + q[..., None, None] * di[..., :, None] * dj[..., None, :]
    assert deriv is not None
    assert second is not None
    return _finish(y, deriv, second, n)


def _promote(
    value: Array, deriv: Array | None, second: Array | None, left: bool
) -> tuple[Array, Array | None, Array | None]:
    """Give 1-D operands a matrix shape. Parameter axes are moved to the front.

    ``deriv`` becomes ``(n, *S)`` and ``second`` becomes ``(n, n, *S)``.
    """
    if value.ndim == 0:
        raise ValueError("matmul: operands must be at least 1-D")
    dn = None if deriv is None else np.moveaxis(deriv, -1, 0)
    sn = None if second is None else np.moveaxis(second, (-2, -1), (0, 1))
    if value.ndim == 1:
        axis = -2 if left else -1
        value = np.expand_dims(value, axis)
        dn = None if dn is None else np.expand_dims(dn, axis)
        sn = None if sn is None else np.expand_dims(sn, axis)
    return value, dn, sn


def _matmul(a_in: Any, b_in: Any) -> Hessian:
    (av, ad, a2), (bv, bd, b2) = _split(a_in), _split(b_in)
    n = _common_n([(av, ad, a2), (bv, bd, b2)])
    value = np.asarray(np.matmul(av, bv), dtype=np.float64)  # validates shapes
    a1, b1 = av.ndim == 1, bv.ndim == 1
    ap, adn, asn = _promote(av, ad, a2, left=True)
    bp, bdn, bsn = _promote(bv, bd, b2, left=False)
    nbatch = len(np.broadcast_shapes(ap.shape[:-2], bp.shape[:-2]))

    def lead(x: Array, k: int, own: int) -> Array:
        # Insert singleton batch axes after the ``k`` parameter axes so matmul
        # broadcasts the batch dimensions of both operands consistently.
        return x.reshape((*x.shape[:k], *([1] * (nbatch - own)), *x.shape[k:]))

    own_a, own_b = ap.ndim - 2, bp.ndim - 2
    total_d: Array | None = None
    total_s: Array | None = None

    def add(acc: Array | None, term: Array) -> Array:
        return term if acc is None else acc + term

    if adn is not None and asn is not None:
        total_d = add(total_d, np.matmul(lead(adn, 1, own_a), bp))
        total_s = add(total_s, np.matmul(lead(asn, 2, own_a), bp))
    if bdn is not None and bsn is not None:
        total_d = add(total_d, np.matmul(ap, lead(bdn, 1, own_b)))
        total_s = add(total_s, np.matmul(ap, lead(bsn, 2, own_b)))
    if adn is not None and bdn is not None:
        cross = np.matmul(lead(adn, 1, own_a)[:, None], lead(bdn, 1, own_b)[None, :])
        total_s = add(total_s, cross + np.swapaxes(cross, 0, 1))
    assert total_d is not None
    assert total_s is not None
    if a1:
        total_d = np.squeeze(total_d, axis=-2)
        total_s = np.squeeze(total_s, axis=-2)
    if b1:
        total_d = np.squeeze(total_d, axis=-1)
        total_s = np.squeeze(total_s, axis=-1)
    return _finish(
        value,
        np.moveaxis(total_d, 0, -1),
        np.moveaxis(total_s, (0, 1), (-2, -1)),
        n,
    )
