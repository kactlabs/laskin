"""Unit tests for the spherical BSP tree (task 17.1, Requirements 11.4 and 11.5)."""
from __future__ import annotations

import numpy as np
import pytest

from laskin.errors import DimensionError
from laskin.geometry import SphericalRegion
from laskin.geometry._sphere import _Cut

X = [1.0, 0.0, 0.0]
Y = [0.0, 1.0, 0.0]
Z = [0.0, 0.0, 1.0]


class TestExplicitRegions:
    def test_empty_contains_nothing_and_full_everything(self) -> None:
        pts = np.array([X, Y, Z, [0.0, 0.0, -1.0]])
        assert not SphericalRegion.empty().contains(pts).any()
        assert SphericalRegion.full().contains(pts).all()

    def test_flags(self) -> None:
        assert SphericalRegion.empty().is_empty
        assert not SphericalRegion.empty().is_full
        assert SphericalRegion.full().is_full
        assert not SphericalRegion.half_space(Z).is_empty

    def test_complement_of_empty_and_full(self) -> None:
        assert SphericalRegion.empty().complement().is_full
        assert SphericalRegion.full().complement().is_empty


class TestHalfSpace:
    def test_north_hemisphere(self) -> None:
        region = SphericalRegion.half_space(Z)
        assert bool(region.contains(Z))
        assert not bool(region.contains([0.0, 0.0, -1.0]))

    def test_normal_is_normalised(self) -> None:
        region = SphericalRegion.half_space([0.0, 0.0, 5.0])
        assert bool(region.contains([0.0, 0.6, 0.8]))

    def test_boundary_belongs_to_region_and_complement(self) -> None:
        region = SphericalRegion.half_space(Z)
        assert bool(region.contains(X))
        assert bool(region.complement().contains(X))

    def test_complement_swaps_sides(self) -> None:
        region = SphericalRegion.half_space(Z)
        south = [0.0, 0.6, -0.8]
        assert not bool(region.contains(south))
        assert bool(region.complement().contains(south))

    def test_double_complement_is_identity(self) -> None:
        region = SphericalRegion.half_space(Z)
        pts = np.array([[0.0, 0.6, -0.8], [0.0, 0.6, 0.8]])
        np.testing.assert_array_equal(region.complement().complement().contains(pts), [False, True])

    def test_zero_normal_rejected(self) -> None:
        with pytest.raises(ValueError, match="normal"):
            SphericalRegion.half_space([0.0, 0.0, 0.0])

    def test_bad_normal_shape(self) -> None:
        with pytest.raises(DimensionError):
            SphericalRegion.half_space([1.0, 0.0])


class TestTree:
    def _octant(self) -> SphericalRegion:
        # x > 0, y > 0, z > 0 built as a nested tree.
        empty, full = SphericalRegion.empty(), SphericalRegion.full()
        zcut = SphericalRegion.cut(Z, full, empty)
        ycut = SphericalRegion.cut(Y, zcut, empty)
        return SphericalRegion.cut(X, ycut, empty)

    def test_nested_cuts(self) -> None:
        region = self._octant()
        inside = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        outside = np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)
        np.testing.assert_array_equal(region.contains(np.array([inside, outside])), [True, False])

    def test_complement_of_tree(self) -> None:
        region = self._octant()
        rng = np.random.default_rng(1)
        pts = rng.normal(size=(200, 3))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        np.testing.assert_array_equal(region.complement().contains(pts), ~region.contains(pts))

    def test_boundary_point_on_either_side_is_inside(self) -> None:
        # Point on the y=0 plane, inside the x>0, z>0 part.
        assert bool(self._octant().contains([np.sqrt(0.5), 0.0, np.sqrt(0.5)]))

    def test_region_over_a_hemisphere_and_across_the_antimeridian(self) -> None:
        # Union of two hemispheres (x>0 or y>0), larger than a hemisphere.
        region = SphericalRegion.cut(
            X, SphericalRegion.full(), SphericalRegion.half_space(Y)
        )
        assert bool(region.contains([-np.sqrt(0.5), np.sqrt(0.5), 0.0]))
        assert not bool(region.contains([-np.sqrt(0.5), -np.sqrt(0.5), 0.0]))
        assert bool(region.contains([0.0, 0.0, -1.0]))  # pole: on both cuts

    def test_cut_with_identical_children_collapses(self) -> None:
        assert SphericalRegion.cut(X, SphericalRegion.full(), SphericalRegion.full()).is_full
        assert SphericalRegion.cut(X, SphericalRegion.empty(), SphericalRegion.empty()).is_empty


class TestContainsShapes:
    def test_single_point_returns_scalar_bool_array(self) -> None:
        out = SphericalRegion.full().contains(Z)
        assert out.shape == ()
        assert out.dtype == np.bool_

    def test_batch_shape(self) -> None:
        pts = np.tile(np.array(Z), (2, 3, 1))
        assert SphericalRegion.half_space(Z).contains(pts).shape == (2, 3)

    def test_bad_shape(self) -> None:
        with pytest.raises(DimensionError):
            SphericalRegion.full().contains([1.0, 0.0])

    def test_non_unit_point_rejected(self) -> None:
        with pytest.raises(ValueError, match="unit"):
            SphericalRegion.full().contains([2.0, 0.0, 0.0])

    def test_non_finite_rejected(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            SphericalRegion.full().contains([np.nan, 0.0, 0.0])


def _ll(lat: float, lon: float) -> list[float]:
    la, lo = np.radians(lat), np.radians(lon)
    return [float(np.cos(la) * np.cos(lo)), float(np.cos(la) * np.sin(lo)), float(np.sin(la))]


def _winding_inside(ring: np.ndarray, p: np.ndarray) -> bool:
    """Independent test: azimuth sweep of the ring about p is +2 pi when p is inside."""
    total = 0.0
    for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        a2, b2 = a - (a @ p) * p, b - (b @ p) * p
        total += float(np.arctan2(p @ np.cross(a2, b2), a2 @ b2))
    return total > np.pi


def _random_points(count: int, seed: int = 0) -> np.ndarray:
    pts = np.random.default_rng(seed).normal(size=(count, 3))
    out: np.ndarray = pts / np.linalg.norm(pts, axis=1)[:, None]
    return out


class TestPolygon:
    def test_octant_triangle(self) -> None:
        tri = SphericalRegion.polygon([X, Y, Z])
        assert bool(tri.contains(_ll(35.0, 45.0)))
        assert not bool(tri.contains(_ll(-35.0, 45.0)))
        assert not bool(tri.contains([-1.0, 0.0, 0.0]))

    def test_clockwise_order_gives_the_complement(self) -> None:
        tri = SphericalRegion.polygon([X, Z, Y])
        assert not bool(tri.contains(_ll(35.0, 45.0)))
        assert bool(tri.contains(_ll(-35.0, 45.0)))
        assert tri.is_empty is False

    def test_polygon_containing_north_pole(self) -> None:
        ring = [_ll(60.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)]
        region = SphericalRegion.polygon(ring)
        assert bool(region.contains(Z))
        assert not bool(region.contains([0.0, 0.0, -1.0]))
        assert not bool(region.contains(_ll(30.0, 45.0)))

    def test_polygon_crossing_antimeridian(self) -> None:
        ring = [_ll(-20.0, 160.0), _ll(-20.0, -160.0), _ll(20.0, -160.0), _ll(20.0, 160.0)]
        region = SphericalRegion.polygon(ring)
        assert bool(region.contains(_ll(0.0, 180.0)))
        assert bool(region.contains(_ll(0.0, -175.0)))
        assert not bool(region.contains(_ll(0.0, 0.0)))
        assert not bool(region.contains(_ll(0.0, 150.0)))

    def test_larger_than_hemisphere(self) -> None:
        # Clockwise square about the north pole: interior is everything south of 60 N.
        ring = [_ll(60.0, lon) for lon in (0.0, -90.0, 180.0, 90.0)]
        region = SphericalRegion.polygon(ring)
        assert bool(region.contains(_ll(0.0, 10.0)))
        assert bool(region.contains([0.0, 0.0, -1.0]))
        assert not bool(region.contains(Z))

    def test_hole(self) -> None:
        outer = [_ll(80.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)]
        hole = [_ll(85.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)]
        ring = SphericalRegion.polygon(outer, holes=[hole])
        assert not bool(ring.contains(Z))
        assert bool(ring.contains(_ll(82.0, 0.0)))
        assert not bool(ring.contains(_ll(10.0, 30.0)))

    def test_nonconvex_matches_winding_number(self) -> None:
        ring = np.array(
            [_ll(0.0, 0.0), _ll(0.0, 60.0), _ll(50.0, 60.0), _ll(20.0, 30.0), _ll(50.0, 0.0)]
        )
        region = SphericalRegion.polygon(ring)
        pts = _random_points(400)
        expected = np.array([_winding_inside(ring, p) for p in pts])
        assert np.array_equal(region.contains(pts), expected)

    def test_pole_polygon_matches_winding_number(self) -> None:
        ring = np.array([_ll(lat, lon) for lat, lon in
                         [(50, 0), (30, 80), (70, 120), (20, 200), (60, 250), (40, 320)]])
        region = SphericalRegion.polygon(ring)
        pts = _random_points(400, seed=1)
        expected = np.array([_winding_inside(ring, p) for p in pts])
        assert np.array_equal(region.contains(pts), expected)

    def test_complement_of_polygon(self) -> None:
        region = SphericalRegion.polygon([X, Y, Z])
        pts = _random_points(200, seed=2)
        assert np.array_equal(region.complement().contains(pts), ~region.contains(pts))

    def test_many_edges_do_not_exhaust_recursion(self) -> None:
        phi = np.linspace(0.0, 2.0 * np.pi, 3000, endpoint=False)
        ring = np.column_stack([0.5 * np.cos(phi), 0.5 * np.sin(phi), np.full(3000, np.sqrt(0.75))])
        region = SphericalRegion.polygon(ring)
        assert bool(region.contains(Z))
        assert not bool(region.complement().contains(Z))

    @pytest.mark.parametrize(
        "bad", [[X, Y], [X, X, Y], [X, [-1.0, 0.0, 0.0], Y], [X, Y, [0.0, 0.0, 2.0]]]
    )
    def test_invalid_vertices(self, bad: list[list[float]]) -> None:
        with pytest.raises(ValueError):
            SphericalRegion.polygon(bad)

    def test_bad_shape(self) -> None:
        with pytest.raises(DimensionError):
            SphericalRegion.polygon(np.zeros((4, 2)))


class TestCap:
    def test_exact_containment(self) -> None:
        cap = SphericalRegion.cap(Z, 0.5)
        inside = [0.0, np.sin(0.5 - 1e-9), np.cos(0.5 - 1e-9)]
        outside = [0.0, np.sin(0.5 + 1e-9), np.cos(0.5 + 1e-9)]
        assert bool(cap.contains(inside))
        assert not bool(cap.contains(outside))

    def test_polygon_boundary_within_max_error(self) -> None:
        err = 1e-3
        alpha = 0.7
        cap = SphericalRegion.cap([1.0, 2.0, 3.0], alpha, max_error=err)
        axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        pts = _random_points(4000, seed=3)
        dist = np.arccos(np.clip(pts @ axis, -1.0, 1.0))
        poly = SphericalRegion(cap._root)  # the tree without the exact cap
        got = poly.contains(pts)
        assert got[dist < alpha - err * 1.01].all()
        assert not got[dist > alpha + err * 1.01].any()

    def test_smaller_error_gives_more_vertices_but_same_region(self) -> None:
        coarse = SphericalRegion.cap(Z, 1.0, max_error=1e-2)
        fine = SphericalRegion.cap(Z, 1.0, max_error=1e-4)
        assert _depth(fine) > _depth(coarse)

    def test_large_cap_over_hemisphere(self) -> None:
        cap = SphericalRegion.cap(Z, 2.5, max_error=1e-3)
        poly = SphericalRegion(cap._root)
        assert bool(poly.contains(_ll(-30.0, 0.0)))
        assert not bool(poly.contains([0.0, 0.0, -1.0]))
        assert bool(cap.contains(_ll(-30.0, 0.0)))

    def test_complement_is_exact_cap(self) -> None:
        cap = SphericalRegion.cap(Z, 0.5)
        pts = _random_points(300, seed=4)
        inside = cap.contains(pts)
        assert cap.complement().contains(pts)[~inside].all()
        assert bool(cap.complement().contains([0.0, 0.0, -1.0]))
        assert not bool(cap.complement().contains(Z))

    def test_special_half_angles(self) -> None:
        assert SphericalRegion.cap(Z, np.pi).is_full
        half = SphericalRegion.cap(Z, np.pi / 2)
        assert bool(half.contains([1.0, 0.0, 0.0]))
        assert not bool(half.contains([0.0, 0.0, -1.0]))

    @pytest.mark.parametrize("angle", [0.0, -1.0, 4.0, float("nan")])
    def test_invalid_half_angle(self, angle: float) -> None:
        with pytest.raises(ValueError):
            SphericalRegion.cap(Z, angle)

    @pytest.mark.parametrize("err", [0.0, -1e-3, float("inf")])
    def test_invalid_max_error(self, err: float) -> None:
        with pytest.raises(ValueError):
            SphericalRegion.cap(Z, 1.0, max_error=err)

    def test_invalid_axis(self) -> None:
        with pytest.raises(DimensionError):
            SphericalRegion.cap([1.0, 0.0], 1.0)
        with pytest.raises(ValueError):
            SphericalRegion.cap([0.0, 0.0, 0.0], 1.0)


def _depth(region: SphericalRegion) -> int:
    count = 0
    node = region._root
    while isinstance(node, _Cut):
        count += 1
        node = node.inside
    return count
