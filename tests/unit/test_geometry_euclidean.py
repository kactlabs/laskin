"""Unit tests for Euclidean geometry (task 16.2, Requirements 11 and 17.7)."""
from __future__ import annotations

import dataclasses
import itertools
from typing import ClassVar

import numpy as np
import pytest

from laskin.errors import DimensionError
from laskin.geometry import (
    Line3D,
    Plane,
    Polygon2D,
    angle_between,
    convex_hull,
    cross,
    dot,
    norm,
    normalize,
    project,
    smallest_enclosing_circle,
)


class TestVectors:
    def test_basic_operations(self) -> None:
        assert dot([1, 2, 3], [4, 5, 6]) == 32.0
        np.testing.assert_allclose(cross([1, 0, 0], [0, 1, 0]), [0, 0, 1])
        assert norm([3, 4, 0]) == 5.0
        np.testing.assert_allclose(normalize([0, 0, 2]), [0, 0, 1])
        np.testing.assert_allclose(project([1, 2, 3], [0, 0, 5]), [0, 0, 3])

    def test_angle_small_and_antiparallel(self) -> None:
        assert angle_between([1, 0, 0], [1, 1e-10, 0]) == pytest.approx(1e-10, rel=1e-9)
        assert angle_between([1, 0, 0], [-1, 0, 0]) == pytest.approx(np.pi)

    @pytest.mark.req("17.7")
    def test_shape_mismatch_names_shapes(self) -> None:
        with pytest.raises(DimensionError) as info:
            dot([1, 2], [1, 2, 3])
        assert info.value.expected == (3,)
        assert info.value.received == (2,)
        assert "(3,)" in str(info.value)
        assert "(2,)" in str(info.value)

    def test_zero_vector_rejected(self) -> None:
        with pytest.raises(ValueError):
            normalize([0, 0, 0])
        with pytest.raises(ValueError):
            angle_between([0, 0, 0], [1, 0, 0])


class TestLine:
    def test_distance_and_closest_point(self) -> None:
        line = Line3D([0, 0, 0], [2, 0, 0])
        np.testing.assert_allclose(line.direction, [1, 0, 0])
        assert line.distance_to_point([5, 3, 4]) == pytest.approx(5.0)
        np.testing.assert_allclose(line.closest_point([5, 3, 4]), [5, 0, 0])
        np.testing.assert_allclose(line.point_at(2.5), [2.5, 0, 0])

    def test_skew_parallel_and_intersecting(self) -> None:
        a = Line3D([0, 0, 0], [1, 0, 0])
        assert a.distance_to_line(Line3D([0, 0, 2], [0, 1, 0])) == pytest.approx(2.0)
        assert a.distance_to_line(Line3D([0, 3, 0], [1, 0, 0])) == pytest.approx(3.0)
        assert a.distance_to_line(Line3D([1, 1, 0], [0, 1, 0])) == pytest.approx(0.0)

    def test_through(self) -> None:
        line = Line3D.through([1, 1, 1], [1, 1, 3])
        np.testing.assert_allclose(line.direction, [0, 0, 1])

    def test_frozen_and_readonly(self) -> None:
        line = Line3D([0, 0, 0], [1, 0, 0])
        with pytest.raises(dataclasses.FrozenInstanceError):
            line.point = np.zeros(3)  # type: ignore[misc]
        with pytest.raises(ValueError):
            line.direction[0] = 2.0

    @pytest.mark.req("17.7")
    def test_shape_mismatch(self) -> None:
        with pytest.raises(DimensionError):
            Line3D([0, 0], [1, 0, 0])
        with pytest.raises(DimensionError):
            Line3D([0, 0, 0], [1, 0, 0]).distance_to_point([1, 2])


class TestPlane:
    def test_distance_projection(self) -> None:
        plane = Plane([0, 0, 1], [0, 0, 3])
        np.testing.assert_allclose(plane.normal, [0, 0, 1])
        assert plane.signed_distance([4, 5, 3]) == pytest.approx(2.0)
        assert plane.signed_distance([4, 5, -1]) == pytest.approx(-2.0)
        np.testing.assert_allclose(plane.project_point([4, 5, 3]), [4, 5, 1])

    def test_from_points_orientation(self) -> None:
        plane = Plane.from_points([0, 0, 0], [1, 0, 0], [0, 1, 0])
        np.testing.assert_allclose(plane.normal, [0, 0, 1])
        with pytest.raises(ValueError):
            Plane.from_points([0, 0, 0], [1, 0, 0], [2, 0, 0])

    def test_line_intersection(self) -> None:
        plane = Plane([0, 0, 1], [0, 0, 1])
        hit = plane.intersect_line(Line3D([1, 2, 5], [0, 0, -1]))
        assert hit is not None
        np.testing.assert_allclose(hit, [1, 2, 1])
        assert plane.intersect_line(Line3D([0, 0, 5], [1, 0, 0])) is None

    def test_plane_intersection(self) -> None:
        a = Plane([0, 0, 1], [0, 0, 1])
        b = Plane([0, 2, 0], [0, 1, 0])
        line = a.intersect_plane(b)
        assert line is not None
        assert abs(line.direction[0]) == pytest.approx(1.0)
        assert a.signed_distance(line.point) == pytest.approx(0.0, abs=1e-12)
        assert b.signed_distance(line.point) == pytest.approx(0.0, abs=1e-12)
        assert a.intersect_plane(Plane([0, 0, 4], [0, 0, 2])) is None

    @pytest.mark.req("17.7")
    def test_shape_mismatch(self) -> None:
        with pytest.raises(DimensionError):
            Plane([0, 0, 0, 0], [0, 0, 1])


class TestPolygon:
    SQUARE: ClassVar[list[list[float]]] = [[0, 0], [2, 0], [2, 2], [0, 2]]

    def test_area_orientation(self) -> None:
        ccw = Polygon2D(self.SQUARE)
        cw = Polygon2D(self.SQUARE[::-1])
        assert ccw.area == pytest.approx(4.0)
        assert ccw.signed_area == pytest.approx(4.0)
        assert cw.signed_area == pytest.approx(-4.0)
        assert (ccw.orientation, cw.orientation) == (1, -1)
        assert Polygon2D([[0, 0], [1, 1], [2, 2]]).orientation == 0
        assert ccw.perimeter == pytest.approx(8.0)
        np.testing.assert_allclose(ccw.centroid, [1, 1])

    def test_contains_concave(self) -> None:
        poly = Polygon2D([[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]])
        assert poly.contains([2, 0.5])
        assert not poly.contains([2, 3])
        assert not poly.contains([5, 1])
        assert poly.contains([4, 2])  # on an edge
        assert poly.contains([0, 0])  # on a vertex

    @pytest.mark.req("17.7")
    def test_shape_errors(self) -> None:
        with pytest.raises(DimensionError) as info:
            Polygon2D([[0, 0], [1, 1]])
        assert info.value.received == (2, 2)
        with pytest.raises(DimensionError):
            Polygon2D([[0, 0, 0]] * 3)
        with pytest.raises(DimensionError):
            Polygon2D(self.SQUARE).contains([1, 2, 3])

    def test_frozen(self) -> None:
        poly = Polygon2D(self.SQUARE)
        with pytest.raises(dataclasses.FrozenInstanceError):
            poly.vertices = np.zeros((3, 2))  # type: ignore[misc]
        with pytest.raises(ValueError):
            poly.vertices[0, 0] = 9.0


class TestHull:
    def test_square_with_interior_and_collinear(self) -> None:
        pts = [[0, 0], [1, 0], [2, 0], [2, 2], [1, 1], [0, 2], [0, 0]]
        np.testing.assert_allclose(convex_hull(pts), [[0, 0], [2, 0], [2, 2], [0, 2]])

    def test_degenerate(self) -> None:
        assert convex_hull([[1, 1]]).shape == (1, 2)
        assert convex_hull([[1, 1], [1, 1]]).shape == (1, 2)
        np.testing.assert_allclose(convex_hull([[0, 0], [1, 1], [2, 2]]), [[0, 0], [2, 2]])

    def test_random_hull_contains_all_points(self) -> None:
        pts = np.random.default_rng(1).normal(size=(200, 2))
        hull = convex_hull(pts)
        poly = Polygon2D(hull)
        assert poly.orientation == 1
        assert all(poly.contains(p) for p in pts)

    @pytest.mark.req("17.7")
    def test_shape_error(self) -> None:
        with pytest.raises(DimensionError) as info:
            convex_hull([[1, 2, 3]])
        assert info.value.received == (1, 3)


class TestEnclosingCircle:
    def test_single_and_pair(self) -> None:
        c = smallest_enclosing_circle([[3, 4]])
        assert c.radius == 0.0
        c = smallest_enclosing_circle([[0, 0], [4, 0]])
        np.testing.assert_allclose(c.center, [2, 0])
        assert c.radius == pytest.approx(2.0)

    def test_right_triangle_uses_hypotenuse(self) -> None:
        c = smallest_enclosing_circle([[0, 0], [2, 0], [0, 2]])
        np.testing.assert_allclose(c.center, [1, 1])
        assert c.radius == pytest.approx(np.sqrt(2))


    def test_acute_triangle_circumcircle(self) -> None:
        c = smallest_enclosing_circle([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.5]])
        for p in ([-1, 0], [1, 0], [0, 1.5]):
            assert np.hypot(*(np.array(p) - c.center)) == pytest.approx(c.radius)

    def test_matches_brute_force(self) -> None:
        pts = np.random.default_rng(3).uniform(-5, 5, size=(12, 2))
        c = smallest_enclosing_circle(pts)
        assert all(c.contains(p) for p in pts)
        best = np.inf
        for i, j in itertools.combinations(range(12), 2):
            ctr = (pts[i] + pts[j]) / 2
            r = np.hypot(*(pts[i] - pts[j])) / 2
            if np.all(np.hypot(*(pts - ctr).T) <= r + 1e-12):
                best = min(best, r)
        for i, j, k in itertools.combinations(range(12), 3):
            a, b, d = pts[i], pts[j], pts[k]
            det = 2 * (a[0] * (b[1] - d[1]) + b[0] * (d[1] - a[1]) + d[0] * (a[1] - b[1]))
            ux = ((a @ a) * (b[1] - d[1]) + (b @ b) * (d[1] - a[1]) + (d @ d) * (a[1] - b[1])) / det
            uy = ((a @ a) * (d[0] - b[0]) + (b @ b) * (a[0] - d[0]) + (d @ d) * (b[0] - a[0])) / det
            ctr = np.array([ux, uy])
            r = np.hypot(*(a - ctr))
            if np.all(np.hypot(*(pts - ctr).T) <= r + 1e-12):
                best = min(best, r)
        assert c.radius == pytest.approx(best, rel=1e-9)

    def test_duplicates_and_collinear(self) -> None:
        c = smallest_enclosing_circle([[0, 0], [1, 0], [3, 0], [3, 0]])
        np.testing.assert_allclose(c.center, [1.5, 0])
        assert c.radius == pytest.approx(1.5)

    def test_frozen(self) -> None:
        c = smallest_enclosing_circle([[0, 0], [2, 0]])
        with pytest.raises(dataclasses.FrozenInstanceError):
            c.radius = 1.0  # type: ignore[misc]

    @pytest.mark.req("17.7")
    def test_shape_error(self) -> None:
        with pytest.raises(DimensionError):
            smallest_enclosing_circle(np.array([1.0, 2.0]))
