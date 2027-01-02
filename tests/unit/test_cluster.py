"""Unit tests for ``laskin.cluster`` (task 23.1)."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from laskin.cluster import dbscan, distance_matrix, fuzzy_kmeans, kmeans
from laskin.errors import DimensionError


def _blobs() -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(3)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    return np.vstack([c + 0.3 * rng.standard_normal((20, 2)) for c in centers])


def _same_partition(a: npt.NDArray[np.intp], b: npt.NDArray[np.intp]) -> bool:
    return bool(np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :]))


@pytest.mark.req("16.1")
def test_kmeans_same_seed_same_clusters() -> None:
    x = _blobs()
    r1 = kmeans(x, 3, np.random.default_rng(5))
    r2 = kmeans(x, 3, np.random.default_rng(5))
    assert np.array_equal(r1.labels, r2.labels)
    assert np.array_equal(r1.centers, r2.centers)


@pytest.mark.req("16.1")
def test_kmeans_recovers_blobs() -> None:
    x = _blobs()
    r = kmeans(x, 3, np.random.default_rng(0))
    truth = np.repeat(np.arange(3), 20).astype(np.intp)
    assert _same_partition(r.labels, truth)
    assert r.inertia < 20.0


@pytest.mark.req("16.1")
def test_fuzzy_same_seed_same_result() -> None:
    x = _blobs()
    r1 = fuzzy_kmeans(x, 3, np.random.default_rng(9))
    r2 = fuzzy_kmeans(x, 3, np.random.default_rng(9))
    assert np.array_equal(r1.memberships, r2.memberships)
    truth = np.repeat(np.arange(3), 20).astype(np.intp)
    assert _same_partition(r1.labels, truth)
    assert np.allclose(r1.memberships.sum(axis=1), 1.0)


@pytest.mark.req("16.1")
def test_fuzzy_point_on_centre_and_rng_type() -> None:
    r = fuzzy_kmeans([[0.0], [0.0], [4.0], [4.0]], 2, np.random.default_rng(1))
    assert np.allclose(r.memberships.sum(axis=1), 1.0)
    with pytest.raises(TypeError):
        kmeans(_blobs(), 2, 0)  # type: ignore[arg-type]


@pytest.mark.req("16.2")
def test_dbscan_noise_is_minus_one() -> None:
    x = np.vstack([_blobs(), [[50.0, 50.0]]])
    r = dbscan(x, eps=1.5, min_samples=4)
    assert r.labels[-1] == -1
    assert r.n_clusters == 3
    assert set(r.labels[:-1].tolist()) == {0, 1, 2}


@pytest.mark.req("16.2")
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean"])
def test_dbscan_builtin_metrics(metric: str) -> None:
    eps = 0.5 if metric != "sqeuclidean" else 0.25
    r = dbscan([[0.0], [0.1], [0.2], [9.0]], eps=eps, min_samples=2, metric=metric)
    assert r.labels.tolist() == [0, 0, 0, -1]


@pytest.mark.req("16.2")
def test_dbscan_custom_distance_matches_builtin() -> None:
    x = _blobs()
    custom = dbscan(x, 1.5, 4, metric=lambda u, v: float(np.linalg.norm(u - v)))
    builtin = dbscan(x, 1.5, 4)
    assert np.array_equal(custom.labels, builtin.labels)


@pytest.mark.req("16.3")
def test_cluster_count_exceeds_points() -> None:
    x = np.zeros((3, 2))
    with pytest.raises(ValueError, match="exceeds"):
        kmeans(x, 4, np.random.default_rng(0))
    with pytest.raises(ValueError, match="exceeds"):
        fuzzy_kmeans(x, 4, np.random.default_rng(0))
    assert kmeans(x, 3, np.random.default_rng(0)).centers.shape == (3, 2)


def test_input_validation() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(DimensionError):
        kmeans([1.0, 2.0], 1, rng)
    with pytest.raises(ValueError):
        kmeans(_blobs(), 0, rng)
    with pytest.raises(ValueError):
        fuzzy_kmeans(_blobs(), 2, rng, m=1.0)
    with pytest.raises(ValueError):
        dbscan(_blobs(), eps=0.0, min_samples=2)
    with pytest.raises(ValueError):
        dbscan(_blobs(), eps=1.0, min_samples=2, metric="bogus")
    with pytest.raises(DimensionError):
        distance_matrix([[0.0, 0.0]], [[1.0]])


def test_distance_matrix_metrics() -> None:
    a, b = [[0.0, 0.0]], [[3.0, 4.0]]
    assert distance_matrix(a, b).item() == 5.0
    assert distance_matrix(a, b, "sqeuclidean").item() == 25.0
    assert distance_matrix(a, b, "manhattan").item() == 7.0
    assert distance_matrix(a, b, "chebyshev").item() == 4.0
    assert distance_matrix([[1.0, 0.0]], [[0.0, 1.0]], "cosine").item() == pytest.approx(1.0)
    assert distance_matrix(a, b, lambda u, v: 2.0).item() == 2.0
    assert distance_matrix(_blobs()).shape == (60, 60)
