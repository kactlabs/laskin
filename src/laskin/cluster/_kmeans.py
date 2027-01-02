"""k-means with k-means++ seeding, and fuzzy k-means (fuzzy c-means)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.cluster._common import Array, IntArray, check_count, points_2d, require_generator

__all__ = ["FuzzyKMeansResult", "KMeansResult", "fuzzy_kmeans", "kmeans"]


@dataclass(frozen=True, slots=True)
class KMeansResult:
    """Result of :func:`kmeans`.

    Attributes:
        centers: Cluster centres, shape ``(k, d)``, in the unit of the points, read-only.
        labels: Cluster index of each point, shape ``(n,)``, values ``0..k-1``, read-only.
        inertia: Sum of squared Euclidean distances to the assigned centre, in the unit squared.
        iterations: Lloyd iterations used by the best run.
    """

    centers: Array
    labels: IntArray
    inertia: float
    iterations: int


@dataclass(frozen=True, slots=True)
class FuzzyKMeansResult:
    """Result of :func:`fuzzy_kmeans`.

    Attributes:
        centers: Cluster centres, shape ``(k, d)``, in the unit of the points, read-only.
        memberships: Degree of membership, shape ``(n, k)``, each row sums to 1, read-only.
        labels: Cluster of highest membership per point, shape ``(n,)``, read-only.
        objective: Fuzzy objective ``sum(u**m * d**2)``, in the unit squared.
        iterations: Iterations used.
    """

    centers: Array
    memberships: Array
    labels: IntArray
    objective: float
    iterations: int


def _sq_dist(points: Array, centers: Array) -> Array:
    diff = points[:, None, :] - centers[None, :, :]
    return np.asarray(np.einsum("nkd,nkd->nk", diff, diff), dtype=float)


def _seed(points: Array, k: int, rng: np.random.Generator) -> Array:
    """k-means++ seeding: each new centre is drawn with probability proportional to D(x)^2."""
    n = points.shape[0]
    chosen = [int(rng.integers(n))]
    closest = _sq_dist(points, points[chosen]).ravel()
    for _ in range(1, k):
        total = float(closest.sum())
        if total <= 0.0:
            # All remaining points coincide with a centre; take an unchosen index.
            remaining = np.setdiff1d(np.arange(n), chosen)
            idx = int(rng.choice(remaining))
        else:
            idx = int(rng.choice(n, p=closest / total))
        chosen.append(idx)
        closest = np.minimum(closest, _sq_dist(points, points[[idx]]).ravel())
    return np.array(points[chosen], dtype=float)


def _lloyd(
    points: Array, k: int, rng: np.random.Generator, max_iter: int, tol: float
) -> tuple[Array, IntArray, float, int]:
    centers = _seed(points, k, rng)
    labels: IntArray = np.zeros(points.shape[0], dtype=np.intp)
    iterations = 0
    for iterations in range(1, max_iter + 1):  # noqa: B007
        d2 = _sq_dist(points, centers)
        labels = np.argmin(d2, axis=1).astype(np.intp)
        new = centers.copy()
        for j in range(k):
            members = points[labels == j]
            if members.shape[0] > 0:
                new[j] = members.mean(axis=0)
            else:
                # Empty cluster: move it to the point farthest from its current centre.
                far = int(np.argmax(d2[np.arange(points.shape[0]), labels]))
                new[j] = points[far]
                d2[far, labels[far]] = 0.0
        shift = float(np.max(np.linalg.norm(new - centers, axis=1)))
        centers = new
        if shift <= tol:
            break
    d2 = _sq_dist(points, centers)
    labels = np.argmin(d2, axis=1).astype(np.intp)
    inertia = float(d2[np.arange(points.shape[0]), labels].sum())
    return centers, labels, inertia, iterations


def _readonly(a: NDArray[Any]) -> None:
    a.setflags(write=False)


def kmeans(
    points: ArrayLike,
    k: int,
    rng: np.random.Generator,
    *,
    n_init: int = 5,
    max_iter: int = 300,
    tol: float = 1e-10,
) -> KMeansResult:
    """Cluster points with Lloyd's k-means, seeded by k-means++.

    The run with the lowest inertia out of ``n_init`` seedings is returned. Distances are
    Euclidean. The same ``rng`` state gives the same clusters; no global random state is used.

    Args:
        points: Coordinates, shape ``(n, d)``, in any consistent unit.
        k: Number of clusters, ``1 <= k <= n``.
        rng: Random generator. It is advanced by the seeding.
        n_init: Number of independent seedings, at least 1.
        max_iter: Maximum Lloyd iterations per seeding, at least 1.
        tol: Stop when no centre moves more than ``tol`` (unit of the points).

    Returns:
        A :class:`KMeansResult`.

    Raises:
        ValueError: If ``k`` exceeds the number of points or is below 1, ``points`` is empty or
            not finite, ``n_init`` or ``max_iter`` is below 1, or ``rng`` is not a Generator
            (``TypeError``).
        DimensionError: If ``points`` is not two-dimensional.

    Example:
        >>> import numpy as np
        >>> from laskin.cluster import kmeans
        >>> pts = [[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]]
        >>> r = kmeans(pts, 2, np.random.default_rng(0))
        >>> bool(r.labels[0] == r.labels[1] != r.labels[2] == r.labels[3])
        True

    Reference:
        Arthur and Vassilvitskii (2007), k-means++: the advantages of careful seeding.
        SODA 2007.
    """
    gen = require_generator(rng)
    x = points_2d(points)
    kk = check_count(k, x.shape[0])
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1")
    best: tuple[Array, IntArray, float, int] | None = None
    for _ in range(n_init):
        run = _lloyd(x, kk, gen, max_iter, float(tol))
        if best is None or run[2] < best[2]:
            best = run
    assert best is not None
    centers, labels, inertia, iterations = best
    _readonly(centers)
    _readonly(labels)
    return KMeansResult(centers, labels, inertia, iterations)


def _memberships(d2: Array, m: float) -> Array:
    n, k = d2.shape
    u = np.zeros((n, k))
    zero = d2 <= 0.0
    has_zero = zero.any(axis=1)
    exponent = 1.0 / (m - 1.0)
    ok = ~has_zero
    inv = (1.0 / d2[ok]) ** exponent
    u[ok] = inv / inv.sum(axis=1, keepdims=True)
    # A point on a centre belongs fully to it (split evenly between coincident centres).
    z = zero[has_zero].astype(float)
    u[has_zero] = z / z.sum(axis=1, keepdims=True)
    return u


def fuzzy_kmeans(
    points: ArrayLike,
    k: int,
    rng: np.random.Generator,
    *,
    m: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-8,
) -> FuzzyKMeansResult:
    """Cluster points with fuzzy k-means (fuzzy c-means), seeded by k-means++.

    Each point gets a membership in every cluster, summing to 1. The fuzzifier ``m`` controls
    the overlap: values near 1 approach hard k-means. Distances are Euclidean. The same
    ``rng`` state gives the same result; no global random state is used.

    Args:
        points: Coordinates, shape ``(n, d)``, in any consistent unit.
        k: Number of clusters, ``1 <= k <= n``.
        rng: Random generator. It is advanced by the seeding.
        m: Fuzzifier, ``m > 1`` (dimensionless).
        max_iter: Maximum iterations, at least 1.
        tol: Stop when no membership changes by more than ``tol`` (dimensionless).

    Returns:
        A :class:`FuzzyKMeansResult`.

    Raises:
        ValueError: If ``k`` exceeds the number of points or is below 1, ``m`` is not above 1
            and finite, ``max_iter`` is below 1, ``points`` is empty or not finite, or ``rng``
            is not a Generator (``TypeError``).
        DimensionError: If ``points`` is not two-dimensional.

    Example:
        >>> import numpy as np
        >>> from laskin.cluster import fuzzy_kmeans
        >>> r = fuzzy_kmeans([[0.0], [0.1], [5.0], [5.1]], 2, np.random.default_rng(0))
        >>> bool(np.allclose(r.memberships.sum(axis=1), 1.0))
        True

    Reference:
        Bezdek (1981), Pattern Recognition with Fuzzy Objective Function Algorithms. Plenum.
    """
    gen = require_generator(rng)
    x = points_2d(points)
    kk = check_count(k, x.shape[0])
    if not np.isfinite(m) or m <= 1.0:
        raise ValueError(f"m must be finite and greater than 1, received {m}")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    centers = _seed(x, kk, gen)
    u = _memberships(_sq_dist(x, centers), m)
    iterations = 0
    for iterations in range(1, max_iter + 1):  # noqa: B007
        w = u**m
        denom = w.sum(axis=0)[:, None]
        centers = (w.T @ x) / np.where(denom > 0.0, denom, 1.0)
        new_u = _memberships(_sq_dist(x, centers), m)
        change = float(np.max(np.abs(new_u - u)))
        u = new_u
        if change <= tol:
            break
    d2 = _sq_dist(x, centers)
    objective = float(((u**m) * d2).sum())
    labels = np.argmax(u, axis=1).astype(np.intp)
    for arr in (centers, u, labels):
        _readonly(arr)
    return FuzzyKMeansResult(centers, u, labels, objective, iterations)
