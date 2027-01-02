"""First-order derivative type."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.diff._rules import ALL_RULES, COMPARISONS, Rule
from laskin.errors import DimensionError

__all__ = ["Gradient"]

Array = NDArray[np.float64]

_UNSUPPORTED_HINT = (
    "Gradient supports NumPy ufuncs and the operators + - * / ** @ only. "
    "Use the laskin operations (lk.concat, lk.norm, lk.dot, lk.cross) for other functions."
)


class Gradient:
    """An array that carries its first derivatives.

    A ``Gradient`` of shape ``S`` with ``n`` parameters stores ``value`` with shape ``S``
    and ``deriv`` with shape ``S + (n,)``. ``deriv[..., k]`` is the derivative with
    respect to parameter ``k``.

    Supported: indexing and slicing, broadcasting, the operators ``+ - * / ** @``,
    comparisons (on values only), and the NumPy ufuncs listed in
    :data:`laskin.diff._rules.ALL_RULES`. A plain array or scalar combined with a
    ``Gradient`` is a constant. Other NumPy functions raise :class:`TypeError`, so
    derivatives are never dropped silently.

    Where a derivative is undefined (for example ``sqrt`` at 0) the derivative is
    non-finite and the value stays correct.

    Args:
        value: Values, shape ``S``.
        deriv: Derivatives, shape ``S + (n,)``.

    Raises:
        DimensionError: If the leading shape of ``deriv`` is not ``value.shape``.

    Example:
        >>> x = Gradient(2.0, [1.0])
        >>> (x * x).deriv
        array([4.])
    """

    __slots__ = ("deriv", "value")
    __array_priority__ = 1000.0

    value: Array
    deriv: Array

    def __init__(self, value: ArrayLike, deriv: ArrayLike) -> None:
        v = np.asarray(value, dtype=np.float64)
        d = np.asarray(deriv, dtype=np.float64)
        if d.ndim == 0 or d.shape[:-1] != v.shape:
            raise DimensionError(
                (*v.shape, d.shape[-1] if d.ndim else 0),
                d.shape,
                context="Gradient deriv must have shape value.shape + (n,)",
            )
        self.value = v
        self.deriv = d

    # --------------------------------------------------- laskin._ops protocol
    @classmethod
    def _concatenate(cls, parts: Sequence[Any], axis: int) -> Gradient:
        """Join ``parts`` (Gradients and plain arrays, all ``ndim >= 1``) along ``axis``.

        Plain parts are constants. The caller has checked the shapes. This is the hook
        that :func:`laskin.concat` calls, so other derivative types provide the same
        method.
        """
        ops = [_split(p) for p in parts]
        n = _common_n(ops)
        ax = axis if axis >= 0 else axis + ops[0][0].ndim
        values = [v for v, _ in ops]
        derivs = [np.zeros((*v.shape, n)) if d is None else d for v, d in ops]
        return Gradient(np.concatenate(values, axis=ax), np.concatenate(derivs, axis=ax))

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
    def T(self) -> Gradient:  # noqa: N802
        """Transpose of the value axes. The parameter axis stays last."""
        nd = self.value.ndim
        axes = (*range(nd - 1, -1, -1), nd)
        return Gradient(self.value.T, self.deriv.transpose(axes))

    def reshape(self, *shape: int | tuple[int, ...]) -> Gradient:
        """Reshape the value axes. The parameter axis is kept."""
        new = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        v = self.value.reshape(cast("tuple[int, ...]", new))
        return Gradient(v, self.deriv.reshape((*v.shape, self.n)))

    def __len__(self) -> int:
        if self.value.ndim == 0:
            raise TypeError("len() of a 0-d Gradient")
        return int(self.value.shape[0])

    def __iter__(self) -> Iterator[Gradient]:
        if self.value.ndim == 0:
            raise TypeError("iteration over a 0-d Gradient")
        return (self[i] for i in range(self.value.shape[0]))

    def __repr__(self) -> str:
        return f"Gradient(value={self.value!r}, deriv={self.deriv!r})"

    # --------------------------------------------------------------- indexing
    def __getitem__(self, index: Any) -> Gradient:
        idx = index if isinstance(index, tuple) else (index,)
        value = np.asarray(self.value[idx])
        deriv = np.asarray(self.deriv[(*idx, slice(None))])
        return Gradient(value, deriv)

    # ----------------------------------------------------- numpy integration
    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        raise TypeError(
            "a Gradient cannot be converted to a NumPy array without losing derivatives; "
            "use .value or .deriv explicitly"
        )

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: Any,
        kwargs: Any,
    ) -> Any:
        name = getattr(func, "__name__", repr(func))
        raise TypeError(f"numpy.{name} is not supported for Gradient. {_UNSUPPORTED_HINT}")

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
            return ufunc(*(x.value if isinstance(x, Gradient) else x for x in inputs))
        rule = ALL_RULES.get(ufunc)
        if rule is None or rule.nin != len(inputs):
            return NotImplemented
        return _apply_rule(rule, inputs)

    # -------------------------------------------------------------- operators
    def __add__(self, other: Any) -> Gradient:
        return _call(np.add, self, other)

    def __radd__(self, other: Any) -> Gradient:
        return _call(np.add, other, self)

    def __sub__(self, other: Any) -> Gradient:
        return _call(np.subtract, self, other)

    def __rsub__(self, other: Any) -> Gradient:
        return _call(np.subtract, other, self)

    def __mul__(self, other: Any) -> Gradient:
        return _call(np.multiply, self, other)

    def __rmul__(self, other: Any) -> Gradient:
        return _call(np.multiply, other, self)

    def __truediv__(self, other: Any) -> Gradient:
        return _call(np.true_divide, self, other)

    def __rtruediv__(self, other: Any) -> Gradient:
        return _call(np.true_divide, other, self)

    def __pow__(self, other: Any) -> Gradient:
        return _call(np.power, self, other)

    def __rpow__(self, other: Any) -> Gradient:
        return _call(np.power, other, self)

    def __matmul__(self, other: Any) -> Gradient:
        return _call(np.matmul, self, other)

    def __rmatmul__(self, other: Any) -> Gradient:
        return _call(np.matmul, other, self)

    def __neg__(self) -> Gradient:
        return _call(np.negative, self)

    def __pos__(self) -> Gradient:
        return _call(np.positive, self)

    def __abs__(self) -> Gradient:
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

_Operand = tuple[Array, "Array | None"]


def _call(ufunc: np.ufunc, *args: Any) -> Gradient:
    return cast("Gradient", ufunc(*args))


def _cmp(ufunc: np.ufunc, a: Any, b: Any) -> NDArray[np.bool_]:
    return cast("NDArray[np.bool_]", ufunc(a, b))


def _split(x: Any) -> _Operand:
    if isinstance(x, Gradient):
        return x.value, x.deriv
    return np.asarray(x, dtype=np.float64), None


def _common_n(ops: list[_Operand]) -> int:
    n: int | None = None
    for _, d in ops:
        if d is None:
            continue
        m = int(d.shape[-1])
        if n is None:
            n = m
        elif m != n:
            raise DimensionError((n,), (m,), context="Gradient parameter count")
    assert n is not None  # at least one operand is a Gradient
    return n


def _finish(value: Array, total: Array, n: int) -> Gradient:
    target = (*value.shape, n)
    if total.shape != target:
        total = np.broadcast_to(total, target).copy()
    return Gradient(value, total)


def _apply_rule(rule: Rule, inputs: tuple[Any, ...]) -> Gradient:
    ops = [_split(x) for x in inputs]
    n = _common_n(ops)
    vals = [v for v, _ in ops]
    y = np.asarray(rule.value(*vals), dtype=np.float64)
    total: Array | None = None
    # Derivative arithmetic may overflow or divide by zero at singular points. The
    # result is then non-finite by design (Requirement 2.4), so do not warn.
    with np.errstate(all="ignore"):
        for i, (_, d) in enumerate(ops):
            if d is None:  # constant argument: no partial needed
                continue
            p = np.asarray(rule.first[i](*vals, y), dtype=np.float64)
            term = p[..., None] * d
            total = term if total is None else total + term
    assert total is not None
    return _finish(y, total, n)


def _promote(value: Array, deriv: Array | None, left: bool) -> tuple[Array, Array | None]:
    """Give 1-D operands a matrix shape. Derivatives are returned with ``n`` first."""
    if value.ndim == 0:
        raise ValueError("matmul: operands must be at least 1-D")
    dn = None if deriv is None else np.moveaxis(deriv, -1, 0)
    if value.ndim == 1:
        if left:
            value = value[None, :]
            dn = None if dn is None else dn[:, None, :]
        else:
            value = value[:, None]
            dn = None if dn is None else dn[:, :, None]
    return value, dn


def _matmul(a_in: Any, b_in: Any) -> Gradient:
    (av, ad), (bv, bd) = _split(a_in), _split(b_in)
    n = _common_n([(av, ad), (bv, bd)])
    value = np.asarray(np.matmul(av, bv), dtype=np.float64)  # validates shapes
    a1, b1 = av.ndim == 1, bv.ndim == 1
    ap, adn = _promote(av, ad, left=True)
    bp, bdn = _promote(bv, bd, left=False)
    nbatch = len(np.broadcast_shapes(ap.shape[:-2], bp.shape[:-2]))

    def lead(dn: Array, own: int) -> Array:
        # Insert singleton batch axes after the parameter axis so matmul broadcasts
        # the batch dimensions of both operands consistently.
        return dn.reshape((dn.shape[0], *([1] * (nbatch - own)), *dn.shape[1:]))

    total: Array | None = None
    if adn is not None:
        total = np.matmul(lead(adn, ap.ndim - 2), bp)
    if bdn is not None:
        term = np.matmul(ap, lead(bdn, bp.ndim - 2))
        total = term if total is None else total + term
    assert total is not None
    if a1:
        total = np.squeeze(total, axis=-2)
    if b1:
        total = np.squeeze(total, axis=-1)
    return _finish(value, np.moveaxis(total, 0, -1), n)
