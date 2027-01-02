"""Unit tests for union, intersection and difference (task 17.3, Requirements 11.3, 11.4).

Every result is checked by point containment on random points against the boolean
combination of the operands' own containment. Random points are never within 1e-12 of a
cut, so the closed-boundary convention does not matter.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import pytest

from laskin.geometry import SphericalRegion

X = [1.0, 0.0, 0.0]
Y = [0.0, 1.0, 0.0]
Z = [0.0, 0.0, 1.0]

_Op = Callable[[SphericalRegion, SphericalRegion], SphericalRegion]
_Truth = Callable[[np.ndarray, np.ndarray], np.ndarray]

OPS: list[tuple[str, _Op, _Truth]] = [
    ("union", lambda a, b: a.union(b), lambda p, q: p | q),
    ("intersection", lambda a, b: a.intersection(b), lambda p, q: p & q),
    ("difference", lambda a, b: a.difference(b), lambda p, q: p & ~q),
]


def _ll(lat: float, lon: float) -> list[float]:
    la, lo = np.radians(lat), np.radians(lon)
    return [float(np.cos(la) * np.cos(lo)), float(np.cos(la) * np.sin(lo)), float(np.sin(la))]


def _points(count: int = 1500, seed: int = 0) -> np.ndarray:
    pts = np.random.default_rng(seed).normal(size=(count, 3))
    out: np.ndarray = pts / np.linalg.norm(pts, axis=1)[:, None]
    return out


def _tree(region: SphericalRegion) -> SphericalRegion:
    """The region's tree alone. A cap tests points exactly, but combines as its polygon."""
    return SphericalRegion(region._root)


def _check(a: SphericalRegion, b: SphericalRegion, seed: int = 0) -> None:
    pts = _points(seed=seed)
    pa, pb = _tree(a).contains(pts), _tree(b).contains(pts)
    for name, op, truth in OPS:
        result = op(a, b)
        assert np.array_equal(result.contains(pts), truth(pa, pb)), name


def _square(lat: float, lon: float, half: float) -> SphericalRegion:
    ring = [
        _ll(lat - half, lon - half),
        _ll(lat - half, lon + half),
        _ll(lat + half, lon + half),
        _ll(lat + half, lon - half),
    ]
    return SphericalRegion.polygon(ring)


class TestBasics:
    def test_half_spaces(self) -> None:
        _check(SphericalRegion.half_space(Z), SphericalRegion.half_space(X))

    def test_overlapping_polygons(self) -> None:
        _check(_square(0.0, 0.0, 30.0), _square(10.0, 20.0, 30.0))

    def test_nonconvex_polygons(self) -> None:
        ring = [_ll(0.0, 0.0), _ll(0.0, 60.0), _ll(50.0, 60.0), _ll(20.0, 30.0), _ll(50.0, 0.0)]
        _check(SphericalRegion.polygon(ring), _square(20.0, 40.0, 25.0))

    def test_operands_are_not_modified(self) -> None:
        a, b = _square(0.0, 0.0, 30.0), _square(10.0, 20.0, 30.0)
        pts = _points()
        before = a.contains(pts), b.contains(pts)
        a.union(b)
        a.intersection(b)
        a.difference(b)
        assert np.array_equal(a.contains(pts), before[0])
        assert np.array_equal(b.contains(pts), before[1])

    def test_result_is_a_region(self) -> None:
        result = _square(0.0, 0.0, 30.0).union(_square(0.0, 40.0, 30.0))
        assert isinstance(result, SphericalRegion)

    def test_redundant_cuts_are_dropped(self) -> None:
        # Hand-built trees that repeat a cut below itself, on both sides.
        north, south = SphericalRegion.half_space(Z), SphericalRegion.half_space([0.0, 0.0, -1.0])
        redundant = SphericalRegion.cut(Z, north, SphericalRegion.empty())
        _check(redundant, _square(10.0, 10.0, 30.0))
        redundant = SphericalRegion.cut(Z, SphericalRegion.empty(), south)
        _check(redundant, _square(-10.0, 10.0, 30.0))
        assert redundant.union(SphericalRegion.cut(Z, north, north)).is_full
        # The inner cut's positive side lies outside the outer cut's negative side.
        redundant = SphericalRegion.cut(Z, north, SphericalRegion.cut(Z, north, south))
        _check(redundant, _square(-10.0, 10.0, 30.0))
        assert redundant.union(_square(0.0, 0.0, 10.0)).is_full

    @pytest.mark.parametrize("other", [None, 3, "x", [1.0, 0.0, 0.0]])
    def test_non_region_rejected(self, other: object) -> None:
        a = SphericalRegion.half_space(Z)
        for method in (a.union, a.intersection, a.difference):
            with pytest.raises(TypeError, match="SphericalRegion"):
                method(other)  # type: ignore[arg-type]


class TestEmptyAndFull:
    @pytest.mark.parametrize("operand", ["empty", "full"])
    def test_with_explicit_leaf(self, operand: str) -> None:
        leaf = SphericalRegion.empty() if operand == "empty" else SphericalRegion.full()
        region = _square(10.0, 10.0, 30.0)
        _check(region, leaf)
        _check(leaf, region)

    def test_leaf_results_are_explicit(self) -> None:
        region = _square(10.0, 10.0, 30.0)
        empty, full = SphericalRegion.empty(), SphericalRegion.full()
        assert region.union(full).is_full
        assert full.union(region).is_full
        assert region.intersection(empty).is_empty
        assert empty.intersection(region).is_empty
        assert region.difference(full).is_empty
        assert empty.difference(region).is_empty
        assert full.difference(full).is_empty
        assert empty.union(empty).is_empty
        assert full.intersection(full).is_full

    def test_disjoint_regions_intersect_to_empty(self) -> None:
        a, b = _square(0.0, 0.0, 10.0), _square(0.0, 90.0, 10.0)
        assert a.intersection(b).is_empty
        assert a.difference(b).contains(_points()).sum() == a.contains(_points()).sum()

    def test_region_and_its_complement(self) -> None:
        region = _square(10.0, 10.0, 30.0)
        assert region.union(region.complement()).is_full
        assert region.intersection(region.complement()).is_empty

    def test_region_with_itself(self) -> None:
        region = _square(10.0, 10.0, 30.0)
        assert region.difference(region).is_empty
        _check(region, region)

    def test_contained_region(self) -> None:
        big, small = _square(0.0, 0.0, 40.0), _square(0.0, 0.0, 10.0)
        assert big.intersection(small).contains(_points()).sum() == small.contains(_points()).sum()
        assert small.difference(big).is_empty
        _check(big, small)


class TestSpecialPositions:
    def test_pole_regions(self) -> None:
        north = SphericalRegion.polygon([_ll(60.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)])
        other = SphericalRegion.polygon([_ll(70.0, lon) for lon in (45.0, 135.0, -135.0, -45.0)])
        _check(north, other)
        assert bool(north.union(other).contains(Z))
        assert bool(north.intersection(other).contains(Z))
        assert not bool(north.difference(other).contains(Z))

    def test_region_crossing_antimeridian(self) -> None:
        a = _square(0.0, 180.0, 20.0)
        b = _square(5.0, 170.0, 20.0)
        _check(a, b)
        assert bool(a.union(b).contains(_ll(0.0, -175.0)))
        assert bool(a.intersection(b).contains(_ll(0.0, 175.0)))
        assert not bool(a.intersection(b).contains(_ll(0.0, -165.0)))

    def test_region_with_hole(self) -> None:
        outer = [_ll(80.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)]
        hole = [_ll(85.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)]
        ring = SphericalRegion.polygon(outer, holes=[hole])
        _check(ring, _square(80.0, 30.0, 20.0))
        filled = ring.union(SphericalRegion.polygon(hole))
        assert bool(filled.contains(Z))
        assert bool(filled.contains(_ll(82.0, 0.0)))

    def test_larger_than_hemisphere(self) -> None:
        # Clockwise square about the north pole: everything south of 60 N.
        big = SphericalRegion.polygon([_ll(60.0, lon) for lon in (0.0, -90.0, 180.0, 90.0)])
        _check(big, _square(10.0, 20.0, 50.0), seed=3)
        _check(big, big.complement().union(_square(0.0, 0.0, 20.0)), seed=4)
        top = SphericalRegion.polygon([_ll(70.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)])
        assert bool(big.union(top).contains(Z))
        assert bool(big.union(top).contains([0.0, 0.0, -1.0]))

    def test_two_large_regions(self) -> None:
        a = SphericalRegion.polygon([_ll(60.0, lon) for lon in (0.0, -90.0, 180.0, 90.0)])
        b = SphericalRegion.polygon([_ll(-60.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)])
        # a is everything south of 60 N and b everything north of 60 S.
        _check(a, b)
        _check(a, b.complement())
        assert a.union(b).is_full
        band = a.intersection(b)
        assert bool(band.contains(_ll(0.0, 123.0)))
        assert not bool(band.contains(Z))
        assert not bool(band.contains([0.0, 0.0, -1.0]))


class TestCaps:
    def test_cap_and_polygon(self) -> None:
        cap = SphericalRegion.cap(_ll(10.0, 10.0), 0.6, max_error=1e-3)
        _check(cap, _square(0.0, 20.0, 25.0))

    def test_cap_and_cap(self) -> None:
        a = SphericalRegion.cap(X, 0.9, max_error=1e-3)
        b = SphericalRegion.cap(_ll(0.0, 40.0), 0.7, max_error=1e-3)
        _check(a, b)

    def test_result_is_a_polygon_not_an_exact_cap(self) -> None:
        a = SphericalRegion.cap(X, 0.9, max_error=1e-3)
        b = SphericalRegion.cap(X, 0.5, max_error=1e-3)
        for result in (a.union(b), a.intersection(b), a.difference(b)):
            assert result._cap is None
        # The combined region still follows the inscribed polygon, not the exact circle.
        assert bool(a.intersection(b).contains(X))

    def test_cap_with_leaf_drops_exactness(self) -> None:
        a = SphericalRegion.cap(X, 0.9, max_error=1e-3)
        assert a.union(SphericalRegion.empty())._cap is None
        assert a.intersection(SphericalRegion.full())._cap is None

    def test_cap_complement_and_union_is_full(self) -> None:
        a = SphericalRegion.cap(X, 0.9, max_error=1e-3)
        assert a.union(a.complement()).is_full
        assert a.intersection(a.complement()).is_empty

    def test_cap_over_hemisphere(self) -> None:
        a = SphericalRegion.cap(X, 2.2, max_error=1e-3)
        b = SphericalRegion.cap([-1.0, 0.0, 0.0], 2.2, max_error=1e-3)
        _check(a, b)
        assert a.union(b).is_full

    def test_cap_at_pole(self) -> None:
        a = SphericalRegion.cap(Z, 0.5, max_error=1e-3)
        _check(a, _square(70.0, 0.0, 15.0))

    def test_default_accuracy_cap_is_practical(self) -> None:
        a = SphericalRegion.cap(X, 0.5, max_error=1e-3)
        b = SphericalRegion.cap(_ll(0.0, 20.0), 0.5, max_error=1e-3)
        start = time.perf_counter()
        a.union(b)
        assert time.perf_counter() - start < 20.0


class TestRandomRegions:
    @pytest.mark.parametrize("seed", range(12))
    def test_random_caps_and_complements(self, seed: int) -> None:
        rng = np.random.default_rng(100 + seed)
        regions = []
        for _ in range(2):
            axis = rng.normal(size=3)
            cap = SphericalRegion.cap(axis, float(rng.uniform(0.2, 2.9)), max_error=1e-2)
            regions.append(cap.complement() if rng.random() < 0.3 else cap)
        _check(regions[0], regions[1], seed=seed)


class TestChained:
    def test_composition_matches_logic(self) -> None:
        a, b, c = _square(0.0, 0.0, 30.0), _square(10.0, 25.0, 30.0), _square(-10.0, 15.0, 25.0)
        pts = _points(seed=7)
        pa, pb, pc = a.contains(pts), b.contains(pts), c.contains(pts)
        result = a.union(b).difference(c).intersection(a.union(c))
        expected = ((pa | pb) & ~pc) & (pa | pc)
        assert np.array_equal(result.contains(pts), expected)

    def test_de_morgan(self) -> None:
        a, b = _square(0.0, 0.0, 30.0), _square(10.0, 25.0, 30.0)
        pts = _points(seed=8)
        left = a.union(b).complement().contains(pts)
        right = a.complement().intersection(b.complement()).contains(pts)
        assert np.array_equal(left, right)
        assert math.isfinite(float(left.sum()))
