"""Piecewise Hermite interpolation with any number of derivatives per sample."""

from __future__ import annotations

from math import factorial

import numpy as np
import numpy.typing as npt

from laskin.errors import DimensionError
from laskin.interpolate._univariate import FloatArray, _Interpolator1D

__all__ = ["HermiteInterpolator"]


def _segment_coefficients(left: FloatArray, right: FloatArray, h: float) -> FloatArray:
    """Power-basis coefficients in ``s = t - x_left`` of the Hermite polynomial on one segment.

    ``left`` and ``right`` have shape ``(d + 1, m)`` and hold derivatives ``0..d`` at the two
    ends. The result has shape ``(2d + 2, m)``, lowest power first.
    """
    d1 = left.shape[0]
    n = 2 * d1
    nodes = np.array([0.0] * d1 + [h] * d1)
    block = [0] * d1 + [1] * d1
    data = (left, right)
    # Divided-difference table; entries with a repeated node use derivative / j!.
    table = np.zeros((n, n, left.shape[1]))
    for i in range(n):
        table[0, i] = data[block[i]][0]
    for j in range(1, n):
        for i in range(j, n):
            if block[i] == block[i - j]:
                table[j, i] = data[block[i]][j] / factorial(j)
            else:
                table[j, i] = (table[j - 1, i] - table[j - 1, i - 1]) / (nodes[i] - nodes[i - j])
    newton = [table[j, j] for j in range(n)]
    poly = newton[-1][None, :]
    for k in range(n - 2, -1, -1):
        nxt = np.zeros((poly.shape[0] + 1, poly.shape[1]))
        nxt[1:] += poly
        nxt[:-1] -= nodes[k] * poly
        nxt[0] += newton[k]
        poly = nxt
    return np.asarray(poly, dtype=np.float64)


class HermiteInterpolator(_Interpolator1D):
    """Piecewise Hermite interpolation using values and derivatives at every sample.

    With ``d`` derivatives per sample (``d = 1`` is position and velocity), each interval
    carries a polynomial of degree ``2d + 1`` that matches the value and derivatives ``1..d``
    at both ends. The result is continuous with ``d`` continuous derivatives.

    Args:
        x: Strictly increasing sample abscissae, shape ``(n,)``, ``n >= 2``, any unit
            (for example seconds).
        values: Derivatives at the samples. Shape ``(n, d + 1)`` or ``(n, d + 1, m)``. Index
            ``values[:, k]`` is the ``k``-th derivative with respect to ``x``, so
            ``values[:, 0]`` is position and ``values[:, 1]`` velocity (units of position per
            unit of ``x``, for example m and m/s).
        extrapolate: Continue the first and last polynomials outside the data. Default
            ``False``.

    Returns:
        Callable: ``f(t, derivative=k)`` returns the ``k``-th derivative at ``t`` with shape
        ``t.shape + values.shape[2:]``.

    Raises:
        DimensionError: ``values`` does not have ``n`` rows or is not at least 2-D, or ``x``
            is not 1-D.
        ValueError: ``x`` is not strictly increasing, data is not finite, ``derivative`` is
            negative, or ``f(t)`` is called outside the data without ``extrapolate=True``.

    Example:
        >>> import numpy as np
        >>> x = np.array([0.0, 1.0])
        >>> f = HermiteInterpolator(x, np.array([[0.0, 1.0], [1.0, 1.0]]))  # y = t
        >>> round(float(f(0.25)), 12), round(float(f(0.25, derivative=1)), 12)
        (0.25, 1.0)

    Reference:
        Burden and Faires, Numerical Analysis, 9th ed., section 3.4; Hermite 1878.
    """

    __slots__ = ("_coef", "_order")

    def __init__(
        self, x: npt.ArrayLike, values: npt.ArrayLike, *, extrapolate: bool = False
    ) -> None:
        super().__init__(x, values, extrapolate=extrapolate)
        if self._y.ndim < 2:
            raise DimensionError((self._x.size, 1), self._y.shape, context="values")
        self._order: int = int(self._y.shape[1]) - 1
        n = self._x.size
        flat = self._y.reshape((n, self._order + 1, -1))
        coef = np.stack(
            [
                _segment_coefficients(flat[i], flat[i + 1], float(self._x[i + 1] - self._x[i]))
                for i in range(n - 1)
            ]
        )
        coef.setflags(write=False)
        self._coef: FloatArray = coef
        self._tail = self._y.shape[2:]

    @property
    def derivatives(self) -> int:
        """Number of derivatives ``d`` stored per sample (0 means plain values)."""
        return self._order

    def _snap(self, order: int) -> FloatArray | None:
        if order > self._order:
            return None
        return np.ascontiguousarray(self._y[:, order])

    def _eval_order(self, t: FloatArray, order: int) -> FloatArray:
        coef = self._coef
        n_coef = coef.shape[1]
        m = coef.shape[2]
        if order >= n_coef:
            return np.zeros((t.size, m))
        x = self._x
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 2)
        s = (t - x[i])[:, None]
        c = coef[i]  # (T, n_coef, m)
        if order:
            powers = np.arange(order, n_coef)
            scale = np.ones(powers.size)
            for k in range(order):
                scale *= powers - k
            c = c[:, order:, :] * scale[None, :, None]
        out = c[:, -1, :]
        for j in range(c.shape[1] - 2, -1, -1):
            out = out * s + c[:, j, :]
        return np.asarray(out, dtype=np.float64)

    def _eval(self, t: FloatArray) -> FloatArray:
        return self._eval_order(t, 0)

    def __call__(self, t: npt.ArrayLike, derivative: int = 0) -> FloatArray:
        """Evaluate the ``derivative``-th derivative at ``t`` (scalar or array)."""
        if derivative < 0:
            raise ValueError(f"derivative must be non-negative, received {derivative}")
        tt = self._points(t)
        return self._finish(tt, self._eval_order(tt.reshape(-1), derivative), derivative)
