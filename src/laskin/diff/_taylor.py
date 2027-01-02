"""Arbitrary-order derivative type in several variables."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from laskin.diff._rules import COMPARISONS
from laskin.errors import DimensionError

__all__ = ["Taylor"]

Array = NDArray[np.float64]

_UNSUPPORTED_HINT = (
    "Taylor supports NumPy ufuncs and the operators + - * / ** @ only. "
    "Use the laskin operations (lk.concat, lk.norm, lk.dot, lk.cross) for other functions."
)


# ---------------------------------------------------------------------------
# Monomial tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class _Table:
    """Index tables for all monomials of ``n`` variables up to total degree ``order``.

    Monomials are ordered by total degree, so index 0 is the constant term.
    """

    nc: int
    exps: NDArray[np.int64]  # (nc, n) exponents
    deg: Array  # (nc,) total degree as float
    index: dict[tuple[int, ...], int]
    first: NDArray[np.intp]  # (n,) index of x_k
    sec_idx: NDArray[np.intp]  # (n, n) index of x_k x_l
    sec_fac: Array  # (n, n) 1 off the diagonal, 2 on it
    left: NDArray[np.intp]  # (P,) pair list of the product: left factor
    right: NDArray[np.intp]  # (P,) right factor
    scatter: Any  # sparse (nc, P): sums the pair products into their monomial


@lru_cache(maxsize=64)
def _table(n: int, order: int) -> _Table:
    exps_list: list[tuple[int, ...]] = []
    for d in range(order + 1):
        for combo in combinations_with_replacement(range(n), d):
            e = [0] * n
            for k in combo:
                e[k] += 1
            exps_list.append(tuple(e))
    nc = len(exps_list)
    index = {e: i for i, e in enumerate(exps_list)}
    exps = np.array(exps_list, dtype=np.int64).reshape(nc, n)
    deg = exps.sum(axis=1).astype(np.float64)
    unit = np.eye(n, dtype=np.int64)
    first = np.array([index[tuple(int(v) for v in unit[k])] for k in range(n)], dtype=np.intp)
    sec_idx = np.zeros((n, n), dtype=np.intp)
    sec_fac = np.ones((n, n))
    if order >= 2:
        for k in range(n):
            for ell in range(n):
                sec_idx[k, ell] = index[tuple(int(v) for v in unit[k] + unit[ell])]
        sec_fac = 1.0 + np.eye(n)
    left: list[int] = []
    right: list[int] = []
    target: list[int] = []
    for i, ei in enumerate(exps_list):
        for j, ej in enumerate(exps_list):
            if deg[i] + deg[j] <= order:
                left.append(i)
                right.append(j)
                target.append(index[tuple(a + b for a, b in zip(ei, ej, strict=True))])
    p = len(left)
    scatter = sparse.csr_array(
        (np.ones(p), (np.array(target, dtype=np.intp), np.arange(p))), shape=(nc, p)
    )
    return _Table(
        nc,
        exps,
        deg,
        index,
        first,
        sec_idx,
        sec_fac,
        np.array(left, dtype=np.intp),
        np.array(right, dtype=np.intp),
        scatter,
    )


def _mul_coeffs(a: Array, b: Array, tab: _Table) -> Array:
    """Product of two truncated series given by coefficient arrays ``(..., nc)``."""
    a, b = np.broadcast_arrays(a, b)
    shape = a.shape
    fa = a.reshape(-1, tab.nc)
    fb = b.reshape(-1, tab.nc)
    pairs = fa[:, tab.left] * fb[:, tab.right]
    out = np.asarray(tab.scatter @ pairs.T).T
    return np.ascontiguousarray(out).reshape(shape)


# ---------------------------------------------------------------------------
# The type
# ---------------------------------------------------------------------------


class Taylor:
    """An array that carries the Taylor coefficients of all monomials up to a total order.

    A ``Taylor`` of shape ``S`` in ``n`` variables with order ``m`` stores ``coeffs`` with
    shape ``S + (nc,)``, where ``nc = C(n + m, m)``. Entry ``coeffs[..., i]`` is the
    coefficient ``c`` of the monomial ``x_1^a_1 ... x_n^a_n`` in
    ``f(x0 + x) = sum c x^a``, so the partial derivative is ``c * a_1! ... a_n!``.
    Monomials are ordered by total degree, and index 0 is the constant term (the value).

    It supports the same operations as :class:`~laskin.diff.Gradient` and
    :class:`~laskin.diff.Hessian`: indexing and slicing, broadcasting, the operators
    ``+ - * / ** @``, comparisons (on values only), and the NumPy ufuncs for arithmetic,
    powers, ``sqrt``, ``exp``, ``log``, trigonometric, inverse trigonometric, hyperbolic,
    ``arctan2`` and ``absolute``. A plain array or scalar combined with a ``Taylor`` is a
    constant. Other NumPy functions raise :class:`TypeError`, and so does combining a
    ``Taylor`` with a ``Gradient`` or ``Hessian``.

    Where a derivative is undefined (for example ``sqrt`` at 0) the coefficients are
    non-finite and the value stays correct.

    Args:
        coeffs: Coefficients, shape ``S + (nc,)``.
        n: Number of variables, at least 1.
        order: Highest total degree kept, at least 1.

    Raises:
        ValueError: If ``n`` or ``order`` is not a positive integer.
        DimensionError: If the last axis of ``coeffs`` does not have ``nc`` entries.

    Example:
        >>> x = Taylor.variables([2.0], order=3)
        >>> (x * x * x).derivative((3,))
        array(6.)
    """

    __slots__ = ("_tab", "coeffs", "n", "order")
    __array_priority__ = 1000.0

    coeffs: Array
    n: int
    order: int

    def __init__(self, coeffs: ArrayLike, n: int, order: int) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError(f"order must be an integer >= 1, got {order!r}")
        tab = _table(n, order)
        c = np.asarray(coeffs, dtype=np.float64)
        if c.ndim == 0 or c.shape[-1] != tab.nc:
            raise DimensionError(
                (*c.shape[:-1], tab.nc),
                c.shape,
                context=f"Taylor coeffs must have {tab.nc} coefficients for n={n}, order={order}",
            )
        self.coeffs = c
        self.n = n
        self.order = order
        self._tab = tab

    @classmethod
    def variables(cls, x: ArrayLike, order: int) -> Taylor:
        """Seed ``x`` as independent variables.

        Every element of ``x`` becomes one variable, numbered in flattened row-major order.

        Args:
            x: Point of expansion, any non-empty shape.
            order: Highest total degree kept, at least 1.

        Returns:
            A ``Taylor`` of the shape of ``x`` with ``x.size`` variables.

        Raises:
            ValueError: If ``x`` is empty or ``order`` is not an integer >= 1.

        Example:
            >>> Taylor.variables([1.0, 2.0], order=2).deriv
            array([[1., 0.],
                   [0., 1.]])
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            raise ValueError("cannot seed derivatives for an empty array")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError(f"order must be an integer >= 1, got {order!r}")
        n = arr.size
        tab = _table(n, order)
        coeffs = np.zeros((n, tab.nc))
        coeffs[:, 0] = arr.reshape(-1)
        coeffs[np.arange(n), tab.first] = 1.0
        return cls(coeffs.reshape((*arr.shape, tab.nc)), n, order)

    # --------------------------------------------------- laskin._ops protocol
    @classmethod
    def _concatenate(cls, parts: Sequence[Any], axis: int) -> Taylor:
        """Join ``parts`` (Taylors and plain arrays, all ``ndim >= 1``) along ``axis``."""
        n, order = _common(parts)
        tab = _table(n, order)
        ax = axis if axis >= 0 else axis + np.ndim(_value_of(parts[0]))
        arrays = [_as_taylor(p, n, order, tab).coeffs for p in parts]
        return Taylor(np.concatenate(arrays, axis=ax), n, order)

    # ------------------------------------------------------------- properties
    @property
    def value(self) -> Array:
        """Values, shape ``S`` (the constant terms)."""
        return self.coeffs[..., 0]

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the value."""
        return self.coeffs.shape[:-1]

    @property
    def ndim(self) -> int:
        """Number of dimensions of the value."""
        return self.coeffs.ndim - 1

    @property
    def size(self) -> int:
        """Number of elements of the value."""
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def deriv(self) -> Array:
        """First derivatives, shape ``S + (n,)``."""
        return np.asarray(self.coeffs[..., self._tab.first])

    @property
    def jacobian(self) -> Array:
        """Alias of :attr:`deriv`."""
        return self.deriv

    @property
    def second(self) -> Array:
        """Second derivatives, shape ``S + (n, n)``. Needs ``order >= 2``."""
        if self.order < 2:
            raise ValueError(f"second derivatives need order >= 2, this Taylor has {self.order}")
        return np.asarray(self.coeffs[..., self._tab.sec_idx] * self._tab.sec_fac)

    def _key(self, alpha: Sequence[int]) -> tuple[int, ...]:
        key = tuple(int(a) for a in alpha)
        if len(key) != self.n or min(key, default=0) < 0 or sum(key) > self.order:
            raise ValueError(
                f"invalid multi-index {tuple(alpha)!r}: need {self.n} non-negative "
                f"exponents with total at most {self.order}"
            )
        return key

    def coefficient(self, alpha: Sequence[int]) -> Array:
        """Taylor coefficient of the monomial with exponents ``alpha``.

        Args:
            alpha: One non-negative exponent per variable, total at most ``order``.

        Returns:
            Array of shape ``S``.

        Raises:
            ValueError: If ``alpha`` is not a valid multi-index.

        Example:
            >>> x = Taylor.variables([2.0], order=2)
            >>> (x * x).coefficient((2,))
            array(1.)
        """
        return np.asarray(self.coeffs[..., self._tab.index[self._key(alpha)]])

    def derivative(self, alpha: Sequence[int]) -> Array:
        """Partial derivative of order ``alpha`` (the coefficient times ``prod(a_i!)``).

        Args:
            alpha: One non-negative exponent per variable, total at most ``order``.

        Returns:
            Array of shape ``S``.

        Raises:
            ValueError: If ``alpha`` is not a valid multi-index.

        Example:
            >>> x = Taylor.variables([2.0], order=3)
            >>> (x * x * x).derivative((2,))
            array(12.)
        """
        key = self._key(alpha)
        factor = math.prod(math.factorial(a) for a in key)
        return np.asarray(self.coeffs[..., self._tab.index[key]] * factor)

    @property
    def T(self) -> Taylor:  # noqa: N802
        """Transpose of the value axes. The coefficient axis stays last."""
        nd = self.ndim
        return Taylor(self.coeffs.transpose((*range(nd - 1, -1, -1), nd)), self.n, self.order)

    def reshape(self, *shape: int | tuple[int, ...]) -> Taylor:
        """Reshape the value axes. The coefficient axis is kept."""
        new = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        target = np.broadcast_to(0.0, self.shape).reshape(cast("tuple[int, ...]", new)).shape
        return Taylor(self.coeffs.reshape((*target, self._tab.nc)), self.n, self.order)

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of a 0-d Taylor")
        return int(self.shape[0])

    def __iter__(self) -> Iterator[Taylor]:
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d Taylor")
        return (self[i] for i in range(self.shape[0]))

    def __repr__(self) -> str:
        return f"Taylor(n={self.n}, order={self.order}, coeffs={self.coeffs!r})"

    def __getitem__(self, index: Any) -> Taylor:
        idx = index if isinstance(index, tuple) else (index,)
        return Taylor(np.asarray(self.coeffs[(*idx, slice(None))]), self.n, self.order)

    # ----------------------------------------------------- numpy integration
    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        raise TypeError(
            "a Taylor cannot be converted to a NumPy array without losing derivatives; "
            "use .value, .coeffs, .deriv or .second explicitly"
        )

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: Any,
        kwargs: Any,
    ) -> Any:
        name = getattr(func, "__name__", repr(func))
        raise TypeError(f"numpy.{name} is not supported for Taylor. {_UNSUPPORTED_HINT}")

    def __array_ufunc__(
        self,
        ufunc: np.ufunc,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc in COMPARISONS:
            return ufunc(*(x.value if isinstance(x, Taylor) else x for x in inputs))
        if ufunc is np.matmul:
            return _matmul(*inputs)
        handler = _HANDLERS.get(ufunc)
        if handler is None or handler[0] != len(inputs):
            return NotImplemented
        n, order = _common(inputs)
        tab = _table(n, order)
        ops = [x if isinstance(x, Taylor) else _plain(x) for x in inputs]
        return handler[1](*ops, tab=tab)

    # -------------------------------------------------------------- operators
    def __add__(self, other: Any) -> Taylor:
        return _call(np.add, self, other)

    def __radd__(self, other: Any) -> Taylor:
        return _call(np.add, other, self)

    def __sub__(self, other: Any) -> Taylor:
        return _call(np.subtract, self, other)

    def __rsub__(self, other: Any) -> Taylor:
        return _call(np.subtract, other, self)

    def __mul__(self, other: Any) -> Taylor:
        return _call(np.multiply, self, other)

    def __rmul__(self, other: Any) -> Taylor:
        return _call(np.multiply, other, self)

    def __truediv__(self, other: Any) -> Taylor:
        return _call(np.true_divide, self, other)

    def __rtruediv__(self, other: Any) -> Taylor:
        return _call(np.true_divide, other, self)

    def __pow__(self, other: Any) -> Taylor:
        return _call(np.power, self, other)

    def __rpow__(self, other: Any) -> Taylor:
        return _call(np.power, other, self)

    def __matmul__(self, other: Any) -> Taylor:
        return _call(np.matmul, self, other)

    def __rmatmul__(self, other: Any) -> Taylor:
        return _call(np.matmul, other, self)

    def __neg__(self) -> Taylor:
        return _call(np.negative, self)

    def __pos__(self) -> Taylor:
        return _call(np.positive, self)

    def __abs__(self) -> Taylor:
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
# Helpers
# ---------------------------------------------------------------------------


def _call(ufunc: np.ufunc, *args: Any) -> Taylor:
    return cast("Taylor", ufunc(*args))


def _cmp(ufunc: np.ufunc, a: Any, b: Any) -> NDArray[np.bool_]:
    return cast("NDArray[np.bool_]", ufunc(a, b))


def _plain(x: Any) -> Array:
    # Any other derivative type (for example Gradient) raises TypeError here.
    return np.asarray(x, dtype=np.float64)


def _value_of(x: Any) -> Any:
    return x.value if isinstance(x, Taylor) else x


def _common(items: Sequence[Any]) -> tuple[int, int]:
    """Number of variables and order shared by the Taylor items."""
    found: tuple[int, int] | None = None
    for item in items:
        if not isinstance(item, Taylor):
            _plain(item)  # rejects Gradient and Hessian with TypeError
            continue
        if found is None:
            found = (item.n, item.order)
        elif item.n != found[0]:
            raise DimensionError((found[0],), (item.n,), context="Taylor variable count")
        elif item.order != found[1]:
            raise DimensionError((found[1],), (item.order,), context="Taylor order")
    assert found is not None  # at least one operand is a Taylor
    return found


def _as_taylor(x: Any, n: int, order: int, tab: _Table) -> Taylor:
    if isinstance(x, Taylor):
        return x
    v = _plain(x)
    coeffs = np.zeros((*v.shape, tab.nc))
    coeffs[..., 0] = v
    return Taylor(coeffs, n, order)


def _make(coeffs: Array, like: Taylor) -> Taylor:
    return Taylor(coeffs, like.n, like.order)


def _with_value(coeffs: Array, value: Array) -> Array:
    """Overwrite the constant term so that the value never depends on derivative arithmetic."""
    coeffs = np.array(coeffs)
    coeffs[..., 0] = value
    return coeffs


def _template(a: Any, b: Any, tab: _Table) -> Taylor:
    return a if isinstance(a, Taylor) else b


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------


def _both(a: Any, b: Any, tab: _Table) -> tuple[Taylor, Taylor]:
    like = _template(a, b, tab)
    return _as_taylor(a, like.n, like.order, tab), _as_taylor(b, like.n, like.order, tab)


def _add(a: Any, b: Any, *, tab: _Table) -> Taylor:
    x, y = _both(a, b, tab)
    return _make(x.coeffs + y.coeffs, x)


def _sub(a: Any, b: Any, *, tab: _Table) -> Taylor:
    x, y = _both(a, b, tab)
    return _make(x.coeffs - y.coeffs, x)


def _mul(a: Any, b: Any, *, tab: _Table) -> Taylor:
    x, y = _both(a, b, tab)
    return _make(_mul_coeffs(x.coeffs, y.coeffs, tab), x)


def _neg(a: Taylor, *, tab: _Table) -> Taylor:
    return _make(-a.coeffs, a)


def _pos(a: Taylor, *, tab: _Table) -> Taylor:
    return _make(a.coeffs.copy(), a)


def _square(a: Taylor, *, tab: _Table) -> Taylor:
    return _mul(a, a, tab=tab)


def _compose(x: Taylor, gs: list[Array], y0: Array) -> Taylor:
    """``f(x)`` from the univariate Taylor coefficients ``gs[k] = f^(k)(x0) / k!``.

    Horner evaluation of ``sum g_k d^k`` with ``d = x - x0``. The value is set from
    ``y0`` so it is correct even where the derivatives are not finite.
    """
    tab = x._tab
    delta = np.array(x.coeffs)
    delta[..., 0] = 0.0
    with np.errstate(all="ignore"):
        acc = np.zeros((*np.shape(gs[-1]), tab.nc))
        acc[..., 0] = gs[-1]
        for k in range(len(gs) - 2, -1, -1):
            acc = _mul_coeffs(acc, delta, tab)
            acc[..., 0] += gs[k]
    return _make(_with_value(acc, y0), x)


def _power_const(x: Taylor, p: Array) -> Taylor:
    """``x ** p`` for a plain exponent ``p``."""
    x0 = x.value
    with np.errstate(all="ignore"):
        y0 = np.asarray(np.power(x0, p), dtype=np.float64)
        gs: list[Array] = []
        binom = np.ones(np.broadcast(x0, p).shape)
        for k in range(x.order + 1):
            if k > 0:
                binom = binom * (p - (k - 1)) / k
            gs.append(np.asarray(np.where(binom == 0.0, 0.0, binom * np.power(x0, p - k))))
    return _compose(x, gs, y0)


def _power(a: Any, b: Any, *, tab: _Table) -> Taylor:
    if not isinstance(b, Taylor):
        assert isinstance(a, Taylor)
        return _power_const(a, _plain(b))
    x, y = _both(a, b, tab)
    with np.errstate(all="ignore"):
        y0 = np.asarray(np.power(x.value, y.value), dtype=np.float64)
        out = _exp(_mul(y, _log(x, tab=tab), tab=tab), tab=tab)
    return _make(_with_value(out.coeffs, y0), x)


def _reciprocal(a: Taylor, *, tab: _Table) -> Taylor:
    return _power_const(a, np.asarray(-1.0))


def _div(a: Any, b: Any, *, tab: _Table) -> Taylor:
    x, y = _both(a, b, tab)
    with np.errstate(all="ignore"):
        y0 = np.asarray(np.true_divide(x.value, y.value), dtype=np.float64)
        out = _mul(x, _reciprocal(y, tab=tab), tab=tab)
    return _make(_with_value(out.coeffs, y0), x)


def _abs(a: Taylor, *, tab: _Table) -> Taylor:
    x0 = a.value
    # Undefined at 0: report NaN rather than picking a sub-gradient.
    sign = np.where(x0 == 0.0, np.nan, np.sign(x0))
    with np.errstate(all="ignore"):
        coeffs = a.coeffs * sign[..., None]
    return _make(_with_value(coeffs, np.abs(x0)), a)


# ---------------------------------------------------------------------------
# Elementary functions
# ---------------------------------------------------------------------------


def _factorials(order: int) -> list[float]:
    return [float(math.factorial(k)) for k in range(order + 1)]


def _exp(a: Taylor, *, tab: _Table) -> Taylor:
    y0 = np.exp(a.value)
    with np.errstate(all="ignore"):
        gs = [y0 / f for f in _factorials(a.order)]
    return _compose(a, gs, y0)


def _log(a: Taylor, *, tab: _Table) -> Taylor:
    x0 = a.value
    y0 = np.log(x0)
    with np.errstate(all="ignore"):
        gs = [y0] + [
            (-1.0) ** (k + 1) / (k * np.power(x0, float(k))) for k in range(1, a.order + 1)
        ]
    return _compose(a, gs, y0)


def _sqrt(a: Taylor, *, tab: _Table) -> Taylor:
    return _power_const(a, np.asarray(0.5))


def _cycle(a: Taylor, first: Array, second: Array, signs: tuple[int, int, int, int]) -> list[Array]:
    """Coefficients of a function whose derivatives cycle through ``first`` and ``second``."""
    out: list[Array] = []
    for k, f in enumerate(_factorials(a.order)):
        base = first if k % 2 == 0 else second
        out.append(signs[k % 4] * base / f)
    return out


def _sin(a: Taylor, *, tab: _Table) -> Taylor:
    s, c = np.sin(a.value), np.cos(a.value)
    return _compose(a, _cycle(a, s, c, (1, 1, -1, -1)), s)


def _cos(a: Taylor, *, tab: _Table) -> Taylor:
    s, c = np.sin(a.value), np.cos(a.value)
    return _compose(a, _cycle(a, c, s, (1, -1, -1, 1)), c)


def _sinh(a: Taylor, *, tab: _Table) -> Taylor:
    s, c = np.sinh(a.value), np.cosh(a.value)
    return _compose(a, _cycle(a, s, c, (1, 1, 1, 1)), s)


def _cosh(a: Taylor, *, tab: _Table) -> Taylor:
    s, c = np.sinh(a.value), np.cosh(a.value)
    return _compose(a, _cycle(a, c, s, (1, 1, 1, 1)), c)


def _ratio(num: Taylor, den: Taylor, y0: Array, tab: _Table) -> Taylor:
    with np.errstate(all="ignore"):
        out = _mul(num, _reciprocal(den, tab=tab), tab=tab)
    return _make(_with_value(out.coeffs, y0), num)


def _tan(a: Taylor, *, tab: _Table) -> Taylor:
    return _ratio(_sin(a, tab=tab), _cos(a, tab=tab), np.tan(a.value), tab)


def _tanh(a: Taylor, *, tab: _Table) -> Taylor:
    return _ratio(_sinh(a, tab=tab), _cosh(a, tab=tab), np.tanh(a.value), tab)


def _euler(a: Taylor) -> Taylor:
    """Euler operator: multiplies the part of degree ``k`` by ``k``."""
    return _make(a.coeffs * a._tab.deg, a)


def _integrate(dy: Taylor, y0: Array) -> Taylor:
    """Inverse of :func:`_euler` on the terms of positive degree, with constant term ``y0``."""
    deg = np.where(dy._tab.deg == 0.0, 1.0, dy._tab.deg)
    coeffs = dy.coeffs / deg
    return _make(_with_value(coeffs, y0), dy)


def _inverse(a: Taylor, y0: Array, weight: Taylor, negate: bool, tab: _Table) -> Taylor:
    """Inverse function ``y`` with ``y' = ±x' / weight``, using ``D y = (D x) / weight``."""
    with np.errstate(all="ignore"):
        dy = _div(_euler(a), weight, tab=tab)
        if negate:
            dy = _neg(dy, tab=tab)
        return _integrate(dy, y0)


def _one_minus_sq(a: Taylor, tab: _Table) -> Taylor:
    return _sub(1.0, _square(a, tab=tab), tab=tab)


def _one_plus_sq(a: Taylor, tab: _Table) -> Taylor:
    return _add(1.0, _square(a, tab=tab), tab=tab)


def _arcsin(a: Taylor, *, tab: _Table) -> Taylor:
    return _inverse(a, np.arcsin(a.value), _sqrt(_one_minus_sq(a, tab), tab=tab), False, tab)


def _arccos(a: Taylor, *, tab: _Table) -> Taylor:
    return _inverse(a, np.arccos(a.value), _sqrt(_one_minus_sq(a, tab), tab=tab), True, tab)


def _arctan(a: Taylor, *, tab: _Table) -> Taylor:
    return _inverse(a, np.arctan(a.value), _one_plus_sq(a, tab), False, tab)


def _arcsinh(a: Taylor, *, tab: _Table) -> Taylor:
    return _inverse(a, np.arcsinh(a.value), _sqrt(_one_plus_sq(a, tab), tab=tab), False, tab)


def _arccosh(a: Taylor, *, tab: _Table) -> Taylor:
    w = _sqrt(_sub(_square(a, tab=tab), 1.0, tab=tab), tab=tab)
    return _inverse(a, np.arccosh(a.value), w, False, tab)


def _arctanh(a: Taylor, *, tab: _Table) -> Taylor:
    return _inverse(a, np.arctanh(a.value), _one_minus_sq(a, tab), False, tab)


def _arctan2(a: Any, b: Any, *, tab: _Table) -> Taylor:
    y, x = _both(a, b, tab)
    y0 = np.arctan2(y.value, x.value)
    with np.errstate(all="ignore"):
        num = _sub(_mul(x, _euler(y), tab=tab), _mul(y, _euler(x), tab=tab), tab=tab)
        weight = _add(_square(y, tab=tab), _square(x, tab=tab), tab=tab)
        dy = _div(num, weight, tab=tab)
    return _integrate(dy, y0)


# ---------------------------------------------------------------------------
# Matrix product
# ---------------------------------------------------------------------------


def _matmul(a_in: Any, b_in: Any) -> Taylor:
    n, order = _common((a_in, b_in))
    tab = _table(n, order)
    a, b = _as_taylor(a_in, n, order, tab), _as_taylor(b_in, n, order, tab)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul: operands must be at least 1-D")
    np.matmul(np.broadcast_to(0.0, a.shape), np.broadcast_to(0.0, b.shape))  # validates the shapes
    a1, b1 = a.ndim == 1, b.ndim == 1
    ap = a.reshape((1, a.shape[0])) if a1 else a
    bp = b.reshape((b.shape[0], 1)) if b1 else b
    # (..., m, k, 1) * (..., 1, k, p) -> sum over k, the third axis from the end.
    prod = _mul(ap[..., :, :, None], bp[..., None, :, :], tab=tab)
    out = prod.coeffs.sum(axis=-3)
    if a1:
        out = np.squeeze(out, axis=-3)
    if b1:
        out = np.squeeze(out, axis=-2)
    return Taylor(out, n, order)


_HANDLERS: dict[np.ufunc, tuple[int, Callable[..., Taylor]]] = {
    np.add: (2, _add),
    np.subtract: (2, _sub),
    np.multiply: (2, _mul),
    np.true_divide: (2, _div),
    np.power: (2, _power),
    np.arctan2: (2, _arctan2),
    np.negative: (1, _neg),
    np.positive: (1, _pos),
    np.square: (1, _square),
    np.reciprocal: (1, _reciprocal),
    np.absolute: (1, _abs),
    np.sqrt: (1, _sqrt),
    np.exp: (1, _exp),
    np.log: (1, _log),
    np.sin: (1, _sin),
    np.cos: (1, _cos),
    np.tan: (1, _tan),
    np.arcsin: (1, _arcsin),
    np.arccos: (1, _arccos),
    np.arctan: (1, _arctan),
    np.sinh: (1, _sinh),
    np.cosh: (1, _cosh),
    np.tanh: (1, _tanh),
    np.arcsinh: (1, _arcsinh),
    np.arccosh: (1, _arccosh),
    np.arctanh: (1, _arctanh),
}
