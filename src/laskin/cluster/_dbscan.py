"""DBSCAN density clustering and the distance functions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from laskin.cluster._common import (
    Array,
    IntArray,
    Metric,
    builtin_name,
    pairwise,
    points_2d,
)
from laskin.errors import DimensionError

__all__ = ["DBSCANResult", "dbscan", "distance_matrix"]

_TREE_P = {"euclidean": 2.0, "manhattan": 1.0, "chebyshev": float("inf")}


@dataclass(frozen=True, slots=True)
class DBSCANResult:
    """Result of :func:`dbscan`.

    Attributes:
        labels: Cluster index per point, shape ``(n,)``. Noise points are ``-1``. Read-only.
        core_indices: Indices of core points, ascending, read-only.
        n_clusters: Number of clusters found, not counting noise.
    """

    labels: IntArray
    core_indices: IntArray
    n_clusters: int


def distance_matrix(
    a: ArrayLike, b: ArrayLike | None = None, metric: Metric = "euclidean"
) -> Array:
    """Pairwise distances between two sets of points.

    Args:
        a: Coordinates, shape ``(n, d)``, in any consistent unit.
        b: Coordinates, shape ``(m, d)``. ``None`` means ``a``.
        metric: ``"euclidean"``, ``"sqeuclidean"`` (unit squared), ``"manhattan"``,
            ``"chebyshev"``, ``"cosine"`` (dimensionless), or a callable taking two
            one-dimensional arrays and returning a finite float.

    Returns:
        Distances, shape ``(n, m)``, in the unit of the points unless stated above.

    Raises:
        DimensionError: If an input is not two-dimensional or the dimensions ``d`` differ.
        ValueError: If the metric is unknown, an input is empty or not finite, or a callable
            returns a non-finite value.

    Example:
        >>> from laskin.cluster import distance_matrix
        >>> distance_matrix([[0.0, 0.0]], [[3.0, 4.0]]).tolist()
        [[5.0]]

    Reference:
        Deza and Deza (2009), Encyclopedia of Distances. Springer.
    """
    pa = points_2d(a, "a")
    pb = pa if b is None else points_2d(b, "b")
    if pa.shape[1] != pb.shape[1]:
        raise DimensionError((pb.shape[0], pa.shape[1]), pb.shape, context="b")
    return pairwise(pa, pb, metric)


def _neighbours(x: Array, eps: float, metric: Metric) -> list[IntArray]:
    n = x.shape[0]
    if isinstance(metric, str) and metric in _TREE_P:
        tree = cKDTree(x)
        found = tree.query_ball_point(x, r=eps, p=_TREE_P[metric])
        return [np.asarray(sorted(cast(list[int], idx)), dtype=np.intp) for idx in found]
    if isinstance(metric, str):
        builtin_name(metric)
    dist = pairwise(x, x, metric)
    return [np.flatnonzero(dist[i] <= eps).astype(np.intp) for i in range(n)]


def dbscan(
    points: ArrayLike,
    eps: float,
    min_samples: int,
    *,
    metric: Metric = "euclidean",
) -> DBSCANResult:
    """Cluster points by density with DBSCAN.

    A point is a core point if at least ``min_samples`` points (itself included) lie within
    ``eps``. Clusters grow from core points. Border points join the first cluster that reaches
    them, in index order. Points reached by no core point are noise and labelled ``-1``. The
    result is deterministic. Custom distance callables are accepted here only.

    Args:
        points: Coordinates, shape ``(n, d)``, in any consistent unit.
        eps: Neighbourhood radius, ``eps > 0``, in the unit of ``metric``.
        min_samples: Core-point threshold, at least 1.
        metric: ``"euclidean"``, ``"sqeuclidean"``, ``"manhattan"``, ``"chebyshev"``,
            ``"cosine"``, or a callable taking two one-dimensional arrays and returning a
            finite non-negative float.

    Returns:
        A :class:`DBSCANResult` with noise labelled ``-1``.

    Raises:
        DimensionError: If ``points`` is not two-dimensional.
        ValueError: If ``eps`` is not positive and finite, ``min_samples`` is below 1,
            ``points`` is empty or not finite, the metric is unknown, or a callable returns a
            non-finite value.

    Example:
        >>> from laskin.cluster import dbscan
        >>> dbscan([[0.0], [0.1], [0.2], [9.0]], eps=0.5, min_samples=2).labels.tolist()
        [0, 0, 0, -1]

    Reference:
        Ester, Kriegel, Sander and Xu (1996), A density-based algorithm for discovering
        clusters. KDD-96.
    """
    x = points_2d(points)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, received {eps}")
    if isinstance(min_samples, bool) or int(min_samples) != min_samples or min_samples < 1:
        raise ValueError(f"min_samples must be an integer of at least 1, received {min_samples!r}")
    n = x.shape[0]
    nbrs = _neighbours(x, float(eps), metric)
    is_core = np.array([len(v) >= min_samples for v in nbrs], dtype=bool)
    labels: IntArray = np.full(n, -1, dtype=np.intp)
    cluster = 0
    for start in range(n):
        if labels[start] != -1 or not is_core[start]:
            continue
        labels[start] = cluster
        stack = [start]
        while stack:
            i = stack.pop()
            if not is_core[i]:
                continue
            for j in nbrs[i]:
                if labels[j] == -1:
                    labels[j] = cluster
                    stack.append(int(j))
        cluster += 1
    core = np.flatnonzero(is_core).astype(np.intp)
    labels.setflags(write=False)
    core.setflags(write=False)
    return DBSCANResult(labels, core, cluster)
