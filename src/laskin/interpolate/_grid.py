"""Interpolation on regular rectilinear grids: bilinear, bicubic and trilinear."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.interpolate import RegularGridInterpolator

from laskin.errors import DimensionError
from laskin.interpolate._univariate import FloatArray, _readonly, check_axis, check_finite

__all__ = ["BicubicInterpolator", "BilinearInterpolator", "TrilinearInterpolator"]


class _GridInterpolator:
    """Shared grid validation, range checking and sample snapping."""

    __slots__ = ("_axes", "_extrapolate", "_rgi", "_values")

    _method: Literal["linear", "cubic"] = "linear"
    _ndim = 2

    def __init__(
        self,
        axes: tuple[npt.ArrayLike, ...],
        values: npt.ArrayLike,
        *,
        extrapolate: bool,
    ) -> None:
        minimum = 4 if self._method == "cubic" else 2
        self._axes: tuple[FloatArray, ...] = tuple(
            check_axis(a, name, minimum=minimum) for a, name in zip(axes, "xyz", strict=False)
        )
        v = np.array(values, dtype=np.float64)
        shape = tuple(a.size for a in self._axes)
        if v.shape != shape:
            raise DimensionError(shape, v.shape, context="values")
        check_finite(v, "values")
        self._values = _readonly(v)
        self._extrapolate = bool(extrapolate)
        self._rgi = RegularGridInterpolator(
            self._axes, v, method=self._method, bounds_error=False, fill_value=None
        )

    @property
    def axes(self) -> tuple[FloatArray, ...]:
        """Grid axes, each of shape ``(n_i,)``, read-only."""
        return self._axes

    @property
    def values(self) -> FloatArray:
        """Grid values with one axis per coordinate, read-only."""
        return self._values

    @property
    def extrapolate(self) -> bool:
        """Whether points outside the grid are evaluated instead of rejected."""
        return self._extrapolate

    def _evaluate(self, *coords: npt.ArrayLike) -> FloatArray:
        if len(coords) != self._ndim:
            raise TypeError(f"expected {self._ndim} coordinates, received {len(coords)}")
        cs = np.broadcast_arrays(*(np.asarray(c, dtype=np.float64) for c in coords))
        shape = cs[0].shape
        for c, ax in zip(cs, self._axes, strict=True):
            ok = (c >= ax[0]) & (c <= ax[-1]) if not self._extrapolate else np.isfinite(c)
            if not np.all(ok):
                raise ValueError(
                    f"point outside the grid range [{ax[0]!r}, {ax[-1]!r}] or not finite; "
                    "pass extrapolate=True to allow extrapolation"
                )
        flat = [c.reshape(-1) for c in cs]
        out = np.asarray(self._rgi(np.stack(flat, axis=1)), dtype=np.float64)
        # Return stored values exactly at grid nodes.
        idx = [
            np.clip(np.searchsorted(ax, c), 0, ax.size - 1)
            for ax, c in zip(self._axes, flat, strict=True)
        ]
        hit = np.ones(out.shape, dtype=bool)
        for ax, c, i in zip(self._axes, flat, idx, strict=True):
            hit &= ax[i] == c
        if np.any(hit):
            out[hit] = self._values[tuple(i[hit] for i in idx)]
        return out.reshape(shape)


class BilinearInterpolator(_GridInterpolator):
    """Bilinear interpolation on a rectilinear grid (wraps ``RegularGridInterpolator``).

    Args:
        x: Strictly increasing first axis, shape ``(nx,)``, ``nx >= 2``, any unit.
        y: Strictly increasing second axis, shape ``(ny,)``, ``ny >= 2``, any unit.
        values: Grid values, shape ``(nx, ny)``, any unit.
        extrapolate: Continue the edge cells outside the grid. Default ``False``.

    Returns:
        Callable: ``f(px, py)`` broadcasts the coordinates and returns an array of that shape.

    Raises:
        DimensionError: ``values`` does not have shape ``(nx, ny)``.
        ValueError: An axis is not strictly increasing, data is not finite, or ``f`` is called
            outside the grid without ``extrapolate=True``.

    Example:
        >>> f = BilinearInterpolator([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [2.0, 3.0]])
        >>> float(f(0.5, 0.5))
        1.5

    Reference:
        Press et al., Numerical Recipes, 3rd ed., section 3.6.
    """

    __slots__ = ()

    def __init__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        values: npt.ArrayLike,
        *,
        extrapolate: bool = False,
    ) -> None:
        super().__init__((x, y), values, extrapolate=extrapolate)

    def __call__(self, x: npt.ArrayLike, y: npt.ArrayLike) -> FloatArray:
        """Evaluate at broadcast coordinates ``x`` and ``y``."""
        return self._evaluate(x, y)


class BicubicInterpolator(_GridInterpolator):
    """Bicubic spline interpolation on a rectilinear grid (wraps SciPy).

    Args:
        x: Strictly increasing first axis, shape ``(nx,)``, ``nx >= 4``, any unit.
        y: Strictly increasing second axis, shape ``(ny,)``, ``ny >= 4``, any unit.
        values: Grid values, shape ``(nx, ny)``, any unit.
        extrapolate: Continue the edge cells outside the grid. Default ``False``.

    Returns:
        Callable: ``f(px, py)`` broadcasts the coordinates and returns an array of that shape.

    Raises:
        DimensionError: ``values`` does not have shape ``(nx, ny)``.
        ValueError: An axis is too short or not strictly increasing, data is not finite, or
            ``f`` is called outside the grid without ``extrapolate=True``.

    Example:
        >>> x = [0.0, 1.0, 2.0, 3.0]
        >>> f = BicubicInterpolator(x, x, [[i + j for j in x] for i in x])
        >>> round(float(f(1.5, 0.5)), 9)
        2.0

    Reference:
        Press et al., Numerical Recipes, 3rd ed., section 3.6.
    """

    __slots__ = ()
    _method: Literal["linear", "cubic"] = "cubic"

    def __init__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        values: npt.ArrayLike,
        *,
        extrapolate: bool = False,
    ) -> None:
        super().__init__((x, y), values, extrapolate=extrapolate)

    def __call__(self, x: npt.ArrayLike, y: npt.ArrayLike) -> FloatArray:
        """Evaluate at broadcast coordinates ``x`` and ``y``."""
        return self._evaluate(x, y)


class TrilinearInterpolator(_GridInterpolator):
    """Trilinear interpolation on a rectilinear grid (wraps ``RegularGridInterpolator``).

    Args:
        x: Strictly increasing first axis, shape ``(nx,)``, ``nx >= 2``, any unit.
        y: Strictly increasing second axis, shape ``(ny,)``, ``ny >= 2``, any unit.
        z: Strictly increasing third axis, shape ``(nz,)``, ``nz >= 2``, any unit.
        values: Grid values, shape ``(nx, ny, nz)``, any unit.
        extrapolate: Continue the edge cells outside the grid. Default ``False``.

    Returns:
        Callable: ``f(px, py, pz)`` broadcasts the coordinates and returns an array of that
        shape.

    Raises:
        DimensionError: ``values`` does not have shape ``(nx, ny, nz)``.
        ValueError: An axis is not strictly increasing, data is not finite, or ``f`` is called
            outside the grid without ``extrapolate=True``.

    Example:
        >>> import numpy as np
        >>> f = TrilinearInterpolator([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], np.ones((2, 2, 2)))
        >>> float(f(0.3, 0.4, 0.5))
        1.0

    Reference:
        Press et al., Numerical Recipes, 3rd ed., section 3.6.
    """

    __slots__ = ()
    _ndim = 3

    def __init__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        z: npt.ArrayLike,
        values: npt.ArrayLike,
        *,
        extrapolate: bool = False,
    ) -> None:
        super().__init__((x, y, z), values, extrapolate=extrapolate)

    def __call__(self, x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike) -> FloatArray:
        """Evaluate at broadcast coordinates ``x``, ``y`` and ``z``."""
        return self._evaluate(x, y, z)
