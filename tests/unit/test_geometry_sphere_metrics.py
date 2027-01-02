"""Unit tests for area, boundary length and distance to boundary.

Task 17.4, Requirements 11.3, 11.5, 18.5 and 18.6.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from laskin.errors import DimensionError
from laskin.geometry import SphericalRegion

X = [1.0, 0.0, 0.0]
Y = [0.0, 1.0, 0.0]
Z = [0.0, 0.0, 1.0]
COARSE = 1e-2


def _ll(lat: float, lon: float) -> list[float]:
    la, lo = np.radians(lat), np.radians(lon)
    return [float(np.cos(la) * np.cos(lo)), float(np.cos(la) * np.sin(lo)), float(np.sin(la))]


def _triangle() -> SphericalRegion:
    return SphericalRegion.polygon([X, Y, Z])


class TestExplicitRegions:
    def test_empty_and_full_area(self) -> None:
        assert SphericalRegion.empty().area == 0.0
        assert SphericalRegion.full().area == 4.0 * math.pi

    def test_empty_and_full_have_no_boundary(self) -> None:
        assert SphericalRegion.empty().boundary_length == 0.0
        assert SphericalRegion.full().boundary_length == 0.0

    def test_empty_and_full_distance(self) -> None:
        pts = np.array([X, Z])
        assert np.all(SphericalRegion.empty().distance_to_boundary(pts) == np.inf)
        assert np.all(SphericalRegion.full().distance_to_boundary(pts) == -np.inf)

    def test_empty_result_of_operation_has_zero_area(self) -> None:
        north = SphericalRegion.half_space(Z)
        assert north.intersection(north.complement()).area == 0.0


class TestExactCaps:
    @pytest.mark.req("18.5")
    def test_cap_area_10_degrees(self) -> None:
        area = SphericalRegion.cap(Z, math.radians(10.0)).area
        assert area == pytest.approx(0.0954557030567, rel=1e-12)

    def test_cap_boundary_length(self) -> None:
        cap = SphericalRegion.cap(X, 0.7)
        assert cap.boundary_length == pytest.approx(2.0 * math.pi * math.sin(0.7), rel=1e-14)

    def test_complement_cap_area(self) -> None:
        cap = SphericalRegion.cap(X, 0.7)
        expected = 4.0 * math.pi - 2.0 * math.pi * (1.0 - math.cos(0.7))
        assert cap.complement().area == pytest.approx(expected, rel=1e-14)
        assert cap.complement().boundary_length == pytest.approx(cap.boundary_length, rel=1e-14)

    def test_cap_distance_is_exact(self) -> None:
        cap = SphericalRegion.cap(Z, 0.5)
        pts = np.array([Z, _ll(90.0 - math.degrees(0.2), 30.0), _ll(90.0 - math.degrees(0.9), 0.0)])
        got = cap.distance_to_boundary(pts)
        np.testing.assert_allclose(got, [-0.5, -0.3, 0.4], atol=1e-13)

    def test_default_cap_tree_is_fast_and_consistent(self) -> None:
        # The tree of a default-max_error cap has about 1400 edges.
        cap = SphericalRegion.cap(Z, math.radians(10.0))
        tree_only = cap.intersection(SphericalRegion.full())
        start = time.perf_counter()
        area = tree_only.area
        length = tree_only.boundary_length
        dist = tree_only.distance_to_boundary(np.array([Z, X]))
        assert time.perf_counter() - start < 20.0
        assert area == pytest.approx(cap.area, abs=1e-6)
        assert length == pytest.approx(cap.boundary_length, rel=1e-5)
        assert dist[0] == pytest.approx(-math.radians(10.0), abs=2e-6)
        assert dist[1] == pytest.approx(math.radians(80.0), abs=2e-6)


class TestPolygons:
    @pytest.mark.req("18.6")
    def test_triangle_with_three_right_angles(self) -> None:
        assert _triangle().area == pytest.approx(math.pi / 2.0, rel=1e-12)

    def test_triangle_boundary_length(self) -> None:
        assert _triangle().boundary_length == pytest.approx(1.5 * math.pi, rel=1e-12)

    def test_triangle_complement(self) -> None:
        tri = _triangle()
        assert tri.complement().area == pytest.approx(4.0 * math.pi - math.pi / 2.0, rel=1e-12)
        assert tri.complement().boundary_length == pytest.approx(tri.boundary_length, rel=1e-12)

    def test_clockwise_polygon_exceeds_hemisphere(self) -> None:
        big = SphericalRegion.polygon([X, Z, Y])
        assert big.area == pytest.approx(4.0 * math.pi - math.pi / 2.0, rel=1e-12)

    def test_hemisphere(self) -> None:
        north = SphericalRegion.half_space(Z)
        assert north.area == pytest.approx(2.0 * math.pi, rel=1e-13)
        assert north.boundary_length == pytest.approx(2.0 * math.pi, rel=1e-13)

    def test_pole_containing_square(self) -> None:
        ring = [_ll(60.0, lon) for lon in (0.0, 90.0, 180.0, -90.0)]
        region = SphericalRegion.polygon(ring)
        assert bool(region.contains(Z))
        # Four edges of a spherical quadrilateral: angle sum minus 2 pi.
        expected = 4.0 * _corner(60.0) - 2.0 * math.pi
        assert region.area == pytest.approx(expected, rel=1e-11)

    def test_lune_across_antimeridian(self) -> None:
        # Quarter of the sphere between meridians 135 and -135 is a lune of 90 degrees.
        ring = [Z, _ll(0.0, 135.0), [0.0, 0.0, -1.0], _ll(0.0, -135.0)]
        lune = SphericalRegion.polygon(ring)
        assert lune.area == pytest.approx(math.pi, rel=1e-12)

    def test_hole_is_subtracted(self) -> None:
        outer = SphericalRegion.polygon([X, Y, Z])
        hole_ring = [_ll(35.0, 30.0), _ll(35.0, 60.0), _ll(55.0, 45.0)]
        hole = SphericalRegion.polygon(hole_ring)
        with_hole = SphericalRegion.polygon([X, Y, Z], holes=[hole_ring])
        assert with_hole.area == pytest.approx(outer.area - hole.area, rel=1e-12)
        assert with_hole.boundary_length == pytest.approx(
            outer.boundary_length + hole.boundary_length, rel=1e-12
        )


def _corner(lat: float) -> float:
    """Interior angle of the four-point ring at a given latitude."""
    a = np.array(_ll(lat, 0.0))
    b = np.array(_ll(lat, 90.0))
    c = np.array(_ll(lat, -90.0))
    t1 = b - (b @ a) * a
    t2 = c - (c @ a) * a
    return float(math.acos(t1 @ t2 / np.linalg.norm(t1) / np.linalg.norm(t2)))


class TestDistance:
    def test_triangle_distances(self) -> None:
        tri = _triangle()
        centre = np.ones(3) / math.sqrt(3.0)
        below = np.array([1.0, 1.0, -1.0]) / math.sqrt(3.0)
        got = tri.distance_to_boundary(np.array([centre, below]))
        edge = math.asin(1.0 / math.sqrt(3.0))
        np.testing.assert_allclose(got, [-edge, edge], atol=1e-12)

    def test_distance_beyond_an_edge_end_uses_vertex(self) -> None:
        tri = _triangle()
        point = np.array(_ll(0.0, -45.0))
        # The nearest boundary point is the vertex X.
        assert tri.distance_to_boundary(point) == pytest.approx(math.radians(45.0), abs=1e-12)

    def test_shape_is_preserved(self) -> None:
        pts = np.tile(np.array(Z), (2, 3, 1))
        assert _triangle().distance_to_boundary(pts).shape == (2, 3)

    def test_sign_matches_contains(self) -> None:
        region = SphericalRegion.cap(X, 0.6, max_error=COARSE).union(
            SphericalRegion.cap(Y, 0.6, max_error=COARSE)
        )
        pts = np.random.default_rng(1).normal(size=(300, 3))
        pts /= np.linalg.norm(pts, axis=1)[:, None]
        assert np.array_equal(region.distance_to_boundary(pts) < 0.0, region.contains(pts))

    def test_union_boundary_distance_of_half_spaces(self) -> None:
        region = SphericalRegion.half_space(Z)
        point = np.array(_ll(20.0, 10.0))
        assert region.distance_to_boundary(point) == pytest.approx(-math.radians(20.0), abs=1e-12)

    def test_rejects_bad_points(self) -> None:
        with pytest.raises(DimensionError):
            _triangle().distance_to_boundary([1.0, 0.0])
        with pytest.raises(ValueError, match="unit"):
            _triangle().distance_to_boundary([2.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="finite"):
            _triangle().distance_to_boundary([math.nan, 0.0, 0.0])


class TestAreaAdditivity:
    @staticmethod
    def _regions() -> list[SphericalRegion]:
        full = SphericalRegion.full()
        return [
            # An unmodified cap has an exact area that differs from its inscribed polygon by
            # up to max_error, so the caps enter as their polygons here.
            SphericalRegion.cap(_ll(10.0, 20.0), 0.6, max_error=COARSE).intersection(full),
            SphericalRegion.cap(_ll(30.0, 50.0), 0.5, max_error=COARSE).intersection(full),
            SphericalRegion.polygon([X, Y, Z]),
            SphericalRegion.polygon([_ll(80.0, 0.0), _ll(80.0, 120.0), _ll(80.0, -120.0)]),
            SphericalRegion.half_space(_ll(40.0, 70.0)),
            SphericalRegion.polygon([X, Z, Y]),
        ]

    def test_inclusion_exclusion(self) -> None:
        regions = self._regions()
        for a in regions:
            for b in regions:
                lhs = a.area + b.area
                rhs = a.union(b).area + a.intersection(b).area
                assert lhs == pytest.approx(rhs, abs=1e-9)

    def test_complement_sums_to_sphere(self) -> None:
        for region in self._regions():
            assert region.area + region.complement().area == pytest.approx(
                4.0 * math.pi, abs=1e-9
            )

    def test_difference_area(self) -> None:
        a, b = self._regions()[:2]
        assert a.difference(b).area == pytest.approx(a.area - a.intersection(b).area, abs=1e-9)

    def test_overlapping_caps_union_boundary_is_shorter_than_sum(self) -> None:
        a, b = self._regions()[:2]
        assert a.union(b).boundary_length < a.boundary_length + b.boundary_length

    def test_modified_coarse_cap_area_is_close_to_exact(self) -> None:
        cap = SphericalRegion.cap(Z, 0.5, max_error=COARSE)
        polygon_only = cap.intersection(SphericalRegion.full())
        assert polygon_only.area == pytest.approx(cap.area, abs=4.0 * COARSE)
        assert polygon_only.area <= cap.area


class TestNearDegenerateCut:
    def test_area_additivity_with_cut_nearly_through_a_vertex_edge(self) -> None:
        """Property 11 counterexample: a cut normal within 1e-7 of -x leaves a 1e-7 edge."""
        tri = [
            [0.8414709848078965, 0.0, -0.5403023058681398],
            [-0.4207354924039481, -0.7287352493911479, -0.5403023058681398],
            [-0.42073549240394864, 0.7287352493911475, -0.5403023058681398],
        ]
        a = SphericalRegion.polygon(tri)
        b = SphericalRegion.half_space([-0.9999999999999929, 0.0, 1.1920928959999971e-07])
        lhs = a.area + b.area
        rhs = a.union(b).area + a.intersection(b).area
        assert abs(lhs - rhs) < 1e-12
        assert abs(a.union(b).area + a.union(b).complement().area - 4.0 * math.pi) < 1e-12
