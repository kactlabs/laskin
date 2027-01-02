"""Input validation and distance helpers shared by the clustering functions."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import cdist

from laskin.errors import DimensionError

Array = NDArray[np.float64]
IntArray = NDArray[np.intp]
Metric = str | Callable[[Array, Array], float]

BUILTIN_METRICS = ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine")
_SCIPY_NAME = {
    "euclidean": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "manhattan": "cityblock",
    "chebyshev": "chebyshev",
    "cosine": "cosine",
}


def points_2d(value: ArrayLike, name: str = "points") -> Array:
    """Return ``value`` as a finite float array of shape ``(n, d)`` with ``n, d >= 1``."""
    arr: Array = np.asarray(value, dtype=float)
    if arr.ndim != 2:
        expected = (arr.size if arr.ndim < 2 else arr.shape[0], -1)
        raise DimensionError(expected, arr.shape, context=name)
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must have at least one point and one coordinate")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be finite")
    return arr


def require_generator(rng: object) -> np.random.Generator:
    """Return ``rng`` if it is a :class:`numpy.random.Generator`, else raise ``TypeError``."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, received {type(rng).__name__}")
    return rng


def check_count(k: int, n: int) -> int:
    """Validate a requested cluster count against ``n`` points."""
    if isinstance(k, bool) or int(k) != k:
        raise ValueError(f"k must be an integer, received {k!r}")
    if k < 1:
        raise ValueError(f"k must be at least 1, received {k}")
    if k > n:
        raise ValueError(f"k = {k} exceeds the number of points {n}")
    return int(k)


def builtin_name(metric: str) -> str:
    """Return ``metric`` if it names a built-in distance, else raise ``ValueError``."""
    if metric not in BUILTIN_METRICS:
        raise ValueError(
            f"unknown metric {metric!r}, choose one of {BUILTIN_METRICS} or a callable"
        )
    return metric


def pairwise(a: Array, b: Array, metric: Metric) -> Array:
    """Distance matrix of shape ``(len(a), len(b))`` for a built-in name or a callable."""
    if callable(metric):
        out: Any = cdist(a, b, metric=metric)
    else:
        name: Any = _SCIPY_NAME[builtin_name(metric)]
        out = cdist(a, b, metric=name)
    result: Array = np.asarray(out, dtype=float)
    if not bool(np.all(np.isfinite(result))):
        raise ValueError("distance function returned a non-finite value")
    return result
