"""One-dimensional interpolators: linear, cubic spline, Akima and Lagrange."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.interpolate import Akima1DInterpolator, CubicSpline

from laskin.errors import DimensionError

__all__ = [
    "AkimaInterpolator",
    "CubicSplineInterpolator",
    "LagrangeInterpolator",
    "LinearInterpolator",
]

FloatArray = npt.NDArray[np.float64]


def _readonly(a: FloatArray) -> FloatArray:
    a.setflags(write=False)
    return a


def check_axis(x: npt.ArrayLike, name: str = "x", *, minimum: int = 2) -> FloatArray:
    """Return ``x`` as a read-only 1-D float array after checking it is a valid axis.

    Raises:
        DimensionError: ``x`` is not one-dimensional.
        ValueError: ``x`` is too short, not finite or not strictly increasing.
    """
    a = np.array(x, dtype=np.float64)
    if a.ndim != 1:
        raise DimensionError((a.size,), a.shape, context=name)
    if a.size < minimum:
        raise ValueError(f"{name} needs at least {minimum} points, received {a.size}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return _readonly(a)


def check_finite(a: FloatArray, name: str) -> None:
    """Raise ``ValueError`` when ``a`` holds NaN or infinity."""
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")


class _Interpolator1D:
    """Shared validation, range checking and sample snapping for 1-D interpolators."""

    __slots__ = ("_extrapolate", "_tail", "_x", "_y")

    _min_points = 2

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike, *, extrapolate: bool = False) -> None:
        self._x = check_axis(x, "x", minimum=self._min_points)
        yy = np.array(y, dtype=np.float64)
        if yy.ndim == 0 or yy.shape[0] != self._x.size:
            raise DimensionError((self._x.size,), yy.shape[:1], context="y")
        check_finite(yy, "y")
        self._y = _readonly(yy)
        self._tail: tuple[int, ...] = yy.shape[1:]
        self._extrapolate = bool(extrapolate)

    @property
    def x(self) -> FloatArray:
        """Sample abscissae, shape ``(n,)``, read-only."""
        return self._x

    @property
    def y(self) -> FloatArray:
        """Sample values, shape ``(n,)`` or ``(n, ...)``, read-only."""
        return self._y

    @property
    def extrapolate(self) -> bool:
        """Whether points outside ``[x[0], x[-1]]`` are evaluated instead of rejected."""
        return self._extrapolate

    def _points(self, t: npt.ArrayLike) -> FloatArray:
        tt = np.asarray(t, dtype=np.float64)
        if not self._extrapolate:
            inside = (tt >= self._x[0]) & (tt <= self._x[-1])
            if not np.all(inside):
                raise ValueError(
                    f"point outside the data range [{self._x[0]!r}, {self._x[-1]!r}] "
                    "or not finite; pass extrapolate=True to allow extrapolation"
                )
        elif not np.all(np.isfinite(tt)):
            raise ValueError("points must be finite")
        return tt

    def _snap(self, order: int) -> FloatArray | None:
        """Sample data of the requested derivative order, or ``None`` when not stored."""
        return self._y if order == 0 else None

    def _finish(self, t: FloatArray, flat: FloatArray, order: int) -> FloatArray:
        """Reshape ``flat`` of shape ``(t.size, m)`` and copy sample data where ``t`` is a knot."""
        out = flat.reshape((t.size, -1)).copy()
        data = self._snap(order)
        if data is not None:
            tf = t.reshape(-1)
            idx = np.clip(np.searchsorted(self._x, tf), 0, self._x.size - 1)
            hit = self._x[idx] == tf
            if np.any(hit):
                out[hit] = data[idx[hit]].reshape((int(hit.sum()), -1))
        return out.reshape(t.shape + self._tail)

    def _flat_y(self) -> FloatArray:
        return self._y.reshape((self._x.size, -1))

    def _eval(self, t: FloatArray) -> FloatArray:
        raise NotImplementedError

    def __call__(self, t: npt.ArrayLike) -> FloatArray:
        """Evaluate at ``t`` (scalar or array). Returns shape ``t.shape + y.shape[1:]``."""
        tt = self._points(t)
        return self._finish(tt, self._eval(tt.reshape(-1)), 0)


class LinearInterpolator(_Interpolator1D):
    """Piecewise linear interpolation.

    Args:
        x: Strictly increasing sample abscissae, shape ``(n,)``, ``n >= 2``, any unit.
        y: Sample values, shape ``(n,)`` or ``(n, m)``, any unit.
        extrapolate: Continue the first and last segments outside the data. Default ``False``.

    Returns:
        Callable: ``f(t)`` returns an array of shape ``t.shape + y.shape[1:]``.

    Raises:
        DimensionError: ``y`` does not have ``n`` rows, or ``x`` is not 1-D.
        ValueError: ``x`` is not strictly increasing, data is not finite, or ``f(t)`` is
            called outside ``[x[0], x[-1]]`` without ``extrapolate=True``.

    Example:
        >>> f = LinearInterpolator([0.0, 1.0, 2.0], [0.0, 10.0, 30.0])
        >>> float(f(1.5))
        20.0

    Reference:
        Press et al., Numerical Recipes, 3rd ed., section 3.1.
    """

    __slots__ = ()

    def _eval(self, t: FloatArray) -> FloatArray:
        x = self._x
        y = self._flat_y()
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 2)
        frac = ((t - x[i]) / (x[i + 1] - x[i]))[:, None]
        return np.asarray(y[i] + (y[i + 1] - y[i]) * frac, dtype=np.float64)


class CubicSplineInterpolator(_Interpolator1D):
    """Cubic spline with not-a-knot end conditions (wraps ``scipy.interpolate.CubicSpline``).

    Args:
        x: Strictly increasing sample abscissae, shape ``(n,)``, ``n >= 4``, any unit.
        y: Sample values, shape ``(n,)`` or ``(n, m)``, any unit.
        extrapolate: Extend the end cubics outside the data. Default ``False``.

    Returns:
        Callable: ``f(t)`` returns an array of shape ``t.shape + y.shape[1:]``.

    Raises:
        DimensionError: ``y`` does not have ``n`` rows, or ``x`` is not 1-D.
        ValueError: ``x`` is too short or not strictly increasing, data is not finite, or
            ``f(t)`` is called outside the data without ``extrapolate=True``.

    Example:
        >>> f = CubicSplineInterpolator([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 8.0, 27.0])
        >>> round(float(f(1.5)), 9)
        3.375

    Reference:
        de Boor, A Practical Guide to Splines, 1978, chapter IV.
    """

    __slots__ = ("_spline",)
    _min_points = 4

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike, *, extrapolate: bool = False) -> None:
        super().__init__(x, y, extrapolate=extrapolate)
        self._spline = CubicSpline(self._x, self._flat_y(), axis=0, extrapolate=True)

    def _eval(self, t: FloatArray) -> FloatArray:
        return np.asarray(self._spline(t), dtype=np.float64)


class AkimaInterpolator(_Interpolator1D):
    """Akima interpolation, a local cubic that avoids overshoot (wraps SciPy).

    Args:
        x: Strictly increasing sample abscissae, shape ``(n,)``, ``n >= 2``, any unit.
        y: Sample values, shape ``(n,)`` or ``(n, m)``, any unit.
        extrapolate: Extend the end cubics outside the data. Default ``False``.

    Returns:
        Callable: ``f(t)`` returns an array of shape ``t.shape + y.shape[1:]``.

    Raises:
        DimensionError: ``y`` does not have ``n`` rows, or ``x`` is not 1-D.
        ValueError: ``x`` is not strictly increasing, data is not finite, or ``f(t)`` is
            called outside the data without ``extrapolate=True``.

    Example:
        >>> f = AkimaInterpolator([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0])
        >>> round(float(f(1.25)), 9)
        1.25

    Reference:
        Akima, J. ACM 17(4), 589-602, 1970.
    """

    __slots__ = ("_akima",)

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike, *, extrapolate: bool = False) -> None:
        super().__init__(x, y, extrapolate=extrapolate)
        self._akima = Akima1DInterpolator(self._x, self._flat_y(), axis=0, extrapolate=True)

    def _eval(self, t: FloatArray) -> FloatArray:
        return np.asarray(self._akima(t), dtype=np.float64)


class LagrangeInterpolator(_Interpolator1D):
    """Global Lagrange polynomial through all samples, in barycentric form.

    The degree is ``n - 1``, so use it for a small number of samples. Many equispaced
    samples give large oscillations near the ends (Runge phenomenon).

    Args:
        x: Strictly increasing sample abscissae, shape ``(n,)``, ``n >= 2``, any unit.
        y: Sample values, shape ``(n,)`` or ``(n, m)``, any unit.
        extrapolate: Evaluate the polynomial outside the data. Default ``False``.

    Returns:
        Callable: ``f(t)`` returns an array of shape ``t.shape + y.shape[1:]``.

    Raises:
        DimensionError: ``y`` does not have ``n`` rows, or ``x`` is not 1-D.
        ValueError: ``x`` is not strictly increasing, data is not finite, or ``f(t)`` is
            called outside the data without ``extrapolate=True``.

    Example:
        >>> f = LagrangeInterpolator([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        >>> round(float(f(1.5)), 12)
        2.25

    Reference:
        Berrut and Trefethen, SIAM Review 46(3), 501-517, 2004.
    """

    __slots__ = ("_w",)

    def __init__(self, x: npt.ArrayLike, y: npt.ArrayLike, *, extrapolate: bool = False) -> None:
        super().__init__(x, y, extrapolate=extrapolate)
        xs = self._x
        scale = (xs[-1] - xs[0]) / 4.0  # keeps the weight products near 1 for large n
        diff = (xs[:, None] - xs[None, :]) / scale
        np.fill_diagonal(diff, 1.0)
        self._w = _readonly(1.0 / np.prod(diff, axis=1))

    def _eval(self, t: FloatArray) -> FloatArray:
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = self._w[None, :] / (t[:, None] - self._x[None, :])
            out: Any = (terms @ self._flat_y()) / terms.sum(axis=1)[:, None]
        return np.asarray(out, dtype=np.float64)  # NaN at knots is replaced by sample data
