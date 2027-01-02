"""Input validation shared by the statistics wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.errors import DimensionError

Array = NDArray[np.float64]


def sample_1d(value: ArrayLike, name: str, *, minimum: int = 2) -> Array:
    """Return ``value`` as a finite 1-D float array with at least ``minimum`` entries."""
    arr: Array = np.asarray(value, dtype=float)
    if arr.ndim != 1:
        raise DimensionError((arr.size,), arr.shape, context=name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if arr.size < minimum:
        raise ValueError(f"{name} needs at least {minimum} observations, received {arr.size}")
    return arr


def same_shape(x: Array, y: Array, name: str) -> None:
    """Raise :class:`DimensionError` unless ``y`` has the shape of ``x``."""
    if x.shape != y.shape:
        raise DimensionError(x.shape, y.shape, context=name)


def finite_scalar(value: float, name: str) -> float:
    """Return ``value`` as a float, rejecting NaN and infinity."""
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def positive_scalar(value: float, name: str) -> float:
    """Return ``value`` as a float that is finite and strictly positive."""
    out = finite_scalar(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive, received {out}")
    return out


def as_float(value: Any) -> float:
    """Convert a SciPy scalar result to a plain float."""
    return float(value)
