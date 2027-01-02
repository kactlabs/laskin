"""v0.3 checkpoint: union area of overlapping sensor footprints against Monte Carlo.

Requirements 11.3, 11.4 and 11.6.

Five footprints: caps over the north pole, across the +-180 degree meridian and at mid
latitude, plus two great-circle polygons (a swath and a square sensor). They overlap in
pairs and in a triple. The union is built with ``SphericalRegion.union``.

Two Monte Carlo checks with ``N`` uniform points from a seeded ``numpy.random.Generator``:

1. The fraction of points inside the union region, times ``4 pi``, must match
   ``union.area`` within ``4`` standard errors, ``4 * 4 pi * sqrt(p (1 - p) / N)``.
2. The same estimate with the exact footprints (``angle to axis < half_angle`` for the caps,
   the polygon test for the polygons) must match within ``4`` standard errors plus the cap
   discretisation bound: each cap polygon lies within ``max_error`` of its circle, so the
   area lost is at most ``max_error`` times the cap perimeter ``2 pi sin(half_angle)``.

With a fixed seed the test is deterministic. The 4-sigma band fails by chance with
probability about 6e-5 for a new seed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.geometry import SphericalRegion

Array = NDArray[np.float64]

_N = 400_000
_SIGMAS = 4.0
_MAX_ERROR = 1e-4
_SEED = 20270101


def _unit(lon_deg: float, lat_deg: float) -> Array:
    lon, lat = math.radians(lon_deg), math.radians(lat_deg)
    return np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])


def _ring(lonlat: list[tuple[float, float]]) -> Array:
    return np.array([_unit(lon, lat) for lon, lat in lonlat])


# (axis, half-angle in radians)
_CAPS: list[tuple[Array, float]] = [
    (_unit(0.0, 90.0), math.radians(25.0)),  # contains the north pole
    (_unit(180.0, 55.0), math.radians(20.0)),  # crosses +-180 deg, overlaps the polar cap
    (_unit(175.0, 35.0), math.radians(15.0)),  # overlaps the previous one
]
_POLYGONS: list[Array] = [
    # Swath along 180 deg, overlapping both antimeridian caps.
    _ring([(160.0, 20.0), (-160.0, 20.0), (-160.0, 45.0), (160.0, 45.0)]),
    # Square sensor overlapping the polar cap.
    _ring([(-40.0, 55.0), (20.0, 55.0), (20.0, 75.0), (-40.0, 75.0)]),
]


def _uniform_sphere(rng: np.random.Generator, n: int) -> Array:
    v = rng.standard_normal((n, 3))
    out: Array = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def _union() -> SphericalRegion:
    regions = [SphericalRegion.cap(a, h, max_error=_MAX_ERROR) for a, h in _CAPS]
    regions += [SphericalRegion.polygon(p) for p in _POLYGONS]
    union = regions[0]
    for r in regions[1:]:
        union = union.union(r)
    return union


def _standard_error(p: float, n: int) -> float:
    return 4.0 * math.pi * math.sqrt(p * (1.0 - p) / n)


@pytest.mark.req("11.3", "11.4")
def test_union_area_matches_monte_carlo() -> None:
    union = _union()
    points = _uniform_sphere(np.random.default_rng(_SEED), _N)
    p = float(np.mean(union.contains(points)))
    estimate = 4.0 * math.pi * p
    se = _standard_error(p, _N)
    assert 0.05 < p < 0.5  # the footprints are neither trivial nor the whole sphere
    assert abs(union.area - estimate) <= _SIGMAS * se, (union.area, estimate, se)


@pytest.mark.req("11.3", "11.4", "11.6")
def test_union_area_matches_exact_footprints() -> None:
    union = _union()
    points = _uniform_sphere(np.random.default_rng(_SEED + 1), _N)
    inside = np.zeros(_N, dtype=bool)
    for axis, half in _CAPS:
        inside |= points @ axis > math.cos(half)
    for ring in _POLYGONS:
        inside |= SphericalRegion.polygon(ring).contains(points)
    p = float(np.mean(inside))
    estimate = 4.0 * math.pi * p
    se = _standard_error(p, _N)
    discretisation = sum(_MAX_ERROR * 2.0 * math.pi * math.sin(h) for _, h in _CAPS)
    assert union.area <= estimate + _SIGMAS * se  # inscribed polygons only lose area
    assert abs(union.area - estimate) <= _SIGMAS * se + discretisation, (
        union.area,
        estimate,
        se,
        discretisation,
    )


@pytest.mark.req("11.3")
def test_union_area_is_below_sum_of_footprints() -> None:
    parts = [SphericalRegion.cap(a, h, max_error=_MAX_ERROR) for a, h in _CAPS]
    parts += [SphericalRegion.polygon(p) for p in _POLYGONS]
    union = _union()
    assert max(r.area for r in parts) < union.area < sum(r.area for r in parts) - 1e-3
