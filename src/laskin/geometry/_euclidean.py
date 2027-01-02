"""Euclidean geometry: 3D vectors, lines and planes, and 2D polygons.

All lengths are in metres and all angles in radians, although the functions are
scale-free and accept any consistent length unit. Result objects are frozen, and the
arrays they hold are read-only. A wrong input shape raises
:class:`laskin.errors.DimensionError`, which names the expected and received shapes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.errors import DimensionError

__all__ = [
    "Circle",
    "Line3D",
    "Plane",
    "Polygon2D",
    "angle_between",
    "convex_hull",
    "cross",
    "dot",
    "norm",
    "normalize",
    "project",
    "smallest_enclosing_circle",
]

_Array = NDArray[np.float64]

# Relative tolerance for geometric predicates (parallel, on-boundary, inside circle).
_REL_TOL = 1e-12


def _frozen(arr: _Array) -> _Array:
    arr = np.array(arr, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _array(value: ArrayLike, name: str, shape: tuple[int, ...]) -> _Array:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.shape != shape:
        raise DimensionError(shape, arr.shape, context=name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _points2d(value: ArrayLike, name: str, minimum: int) -> _Array:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise DimensionError((minimum, 2), arr.shape, context=name)
    if arr.shape[0] < minimum:
        raise DimensionError((minimum, 2), arr.shape, context=name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _unit(v: _Array, name: str) -> _Array:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError(f"{name} must not be the zero vector")
    return v / n


# --------------------------------------------------------------------------- vectors


def dot(a: ArrayLike, b: ArrayLike) -> float:
    """Dot product of two 3D vectors.

    Args:
        a: Vector of shape ``(3,)``.
        b: Vector of shape ``(3,)``.

    Returns:
        The scalar product ``a . b``.

    Raises:
        DimensionError: If either input does not have shape ``(3,)``.

    Example:
        >>> dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
        32.0

    Reference:
        Standard Euclidean inner product.
    """
    return float(np.dot(_array(a, "a", (3,)), _array(b, "b", (3,))))


def cross(a: ArrayLike, b: ArrayLike) -> _Array:
    """Cross product of two 3D vectors in a right-handed frame.

    Args:
        a: Vector of shape ``(3,)``.
        b: Vector of shape ``(3,)``.

    Returns:
        The vector ``a x b``, shape ``(3,)``.

    Raises:
        DimensionError: If either input does not have shape ``(3,)``.

    Example:
        >>> cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).tolist()
        [0.0, 0.0, 1.0]

    Reference:
        Standard right-handed vector product.
    """
    return np.cross(_array(a, "a", (3,)), _array(b, "b", (3,)))


def norm(a: ArrayLike) -> float:
    """Euclidean length of a 3D vector.

    Args:
        a: Vector of shape ``(3,)``.

    Returns:
        The length ``|a|``.

    Raises:
        DimensionError: If the input does not have shape ``(3,)``.

    Example:
        >>> norm([3.0, 4.0, 0.0])
        5.0

    Reference:
        Standard Euclidean norm.
    """
    return float(np.linalg.norm(_array(a, "a", (3,))))


def normalize(a: ArrayLike) -> _Array:
    """Scale a 3D vector to unit length.

    Args:
        a: Vector of shape ``(3,)``. It must not be zero.

    Returns:
        The unit vector in the direction of ``a``.

    Raises:
        DimensionError: If the input does not have shape ``(3,)``.
        ValueError: If the vector is zero or not finite.

    Example:
        >>> normalize([0.0, 0.0, 2.0]).tolist()
        [0.0, 0.0, 1.0]

    Reference:
        Standard vector normalisation.
    """
    return _unit(_array(a, "a", (3,)), "a")


def angle_between(a: ArrayLike, b: ArrayLike) -> float:
    """Unsigned angle between two 3D vectors.

    Args:
        a: Vector of shape ``(3,)``. It must not be zero.
        b: Vector of shape ``(3,)``. It must not be zero.

    Returns:
        The angle in radians, in ``[0, pi]``. It is computed from ``atan2`` of the
        cross and dot products, so it stays accurate for nearly parallel vectors.

    Raises:
        DimensionError: If either input does not have shape ``(3,)``.
        ValueError: If either vector is zero.

    Example:
        >>> round(angle_between([1.0, 0.0, 0.0], [0.0, 2.0, 0.0]), 12)
        1.570796326795

    Reference:
        Kahan, W., "How Futile are Mindless Assessments of Roundoff in Floating-Point
        Computation?", atan2 form of the angle between vectors.
    """
    u = _unit(_array(a, "a", (3,)), "a")
    v = _unit(_array(b, "b", (3,)), "b")
    return float(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v)))


def project(a: ArrayLike, onto: ArrayLike) -> _Array:
    """Orthogonal projection of one 3D vector onto another.

    Args:
        a: Vector of shape ``(3,)`` to project.
        onto: Vector of shape ``(3,)`` that defines the direction. It must not be zero.

    Returns:
        The component of ``a`` parallel to ``onto``.

    Raises:
        DimensionError: If either input does not have shape ``(3,)``.
        ValueError: If ``onto`` is zero.

    Example:
        >>> project([1.0, 2.0, 3.0], [0.0, 0.0, 5.0]).tolist()
        [0.0, 0.0, 3.0]

    Reference:
        Standard orthogonal projection.
    """
    v = _array(a, "a", (3,))
    u = _unit(_array(onto, "onto", (3,)), "onto")
    return u * float(np.dot(v, u))


# ------------------------------------------------------------------- lines and planes


@dataclass(frozen=True, slots=True, init=False)
class Line3D:
    """An infinite line in 3D.

    Args:
        point: A point on the line, shape ``(3,)``.
        direction: Direction of the line, shape ``(3,)``. Stored normalised.

    Raises:
        DimensionError: If an input does not have shape ``(3,)``.
        ValueError: If the direction is zero.

    Attributes:
        point: A point on the line (read-only array).
        direction: Unit direction vector (read-only array).
    """

    point: _Array
    direction: _Array

    def __init__(self, point: ArrayLike, direction: ArrayLike) -> None:
        p = _array(point, "point", (3,))
        d = _unit(_array(direction, "direction", (3,)), "direction")
        object.__setattr__(self, "point", _frozen(p))
        object.__setattr__(self, "direction", _frozen(d))

    @classmethod
    def through(cls, a: ArrayLike, b: ArrayLike) -> Line3D:
        """Line through two distinct points ``a`` and ``b``."""
        pa = _array(a, "a", (3,))
        pb = _array(b, "b", (3,))
        return cls(pa, pb - pa)

    def point_at(self, t: float) -> _Array:
        """Point ``point + t * direction``; ``t`` is the distance from ``point``."""
        return self.point + float(t) * self.direction

    def closest_point(self, p: ArrayLike) -> _Array:
        """Point on the line nearest to ``p``."""
        v = _array(p, "p", (3,)) - self.point
        return self.point + self.direction * float(np.dot(v, self.direction))

    def distance_to_point(self, p: ArrayLike) -> float:
        """Shortest distance from ``p`` to the line."""
        q = _array(p, "p", (3,))
        return float(np.linalg.norm(q - self.closest_point(q)))

    def distance_to_line(self, other: Line3D) -> float:
        """Shortest distance between this line and ``other``. Zero if they meet."""
        n = np.cross(self.direction, other.direction)
        w = other.point - self.point
        nn = float(np.linalg.norm(n))
        if nn <= _REL_TOL:
            return float(np.linalg.norm(w - self.direction * np.dot(w, self.direction)))
        return float(abs(np.dot(w, n)) / nn)


@dataclass(frozen=True, slots=True, init=False)
class Plane:
    """An infinite plane in 3D.

    Args:
        point: A point on the plane, shape ``(3,)``.
        normal: Normal vector, shape ``(3,)``. Stored normalised.

    Raises:
        DimensionError: If an input does not have shape ``(3,)``.
        ValueError: If the normal is zero.

    Attributes:
        point: A point on the plane (read-only array).
        normal: Unit normal vector (read-only array).
    """

    point: _Array
    normal: _Array

    def __init__(self, point: ArrayLike, normal: ArrayLike) -> None:
        p = _array(point, "point", (3,))
        n = _unit(_array(normal, "normal", (3,)), "normal")
        object.__setattr__(self, "point", _frozen(p))
        object.__setattr__(self, "normal", _frozen(n))

    @classmethod
    def from_points(cls, a: ArrayLike, b: ArrayLike, c: ArrayLike) -> Plane:
        """Plane through three points. The normal is ``(b - a) x (c - a)``."""
        pa = _array(a, "a", (3,))
        pb = _array(b, "b", (3,))
        pc = _array(c, "c", (3,))
        n = np.cross(pb - pa, pc - pa)
        if float(np.linalg.norm(n)) <= _REL_TOL * max(1.0, float(np.linalg.norm(pb - pa)) ** 2):
            raise ValueError("the three points are collinear and define no plane")
        return cls(pa, n)

    def signed_distance(self, p: ArrayLike) -> float:
        """Signed distance from ``p`` to the plane, positive on the normal's side."""
        return float(np.dot(_array(p, "p", (3,)) - self.point, self.normal))

    def project_point(self, p: ArrayLike) -> _Array:
        """Point on the plane nearest to ``p``."""
        q = _array(p, "p", (3,))
        return q - self.normal * self.signed_distance(q)

    def intersect_line(self, line: Line3D) -> _Array | None:
        """Point where ``line`` meets the plane, or ``None`` if they are parallel."""
        denom = float(np.dot(line.direction, self.normal))
        if abs(denom) <= _REL_TOL:
            return None
        t = float(np.dot(self.point - line.point, self.normal)) / denom
        return line.point_at(t)

    def intersect_plane(self, other: Plane) -> Line3D | None:
        """Line where ``other`` meets this plane, or ``None`` if they are parallel."""
        d = np.cross(self.normal, other.normal)
        dd = float(np.dot(d, d))
        if dd <= _REL_TOL**2:
            return None
        h1 = float(np.dot(self.normal, self.point))
        h2 = float(np.dot(other.normal, other.point))
        p = (h1 * np.cross(other.normal, d) + h2 * np.cross(d, self.normal)) / dd
        return Line3D(p, d)


# ------------------------------------------------------------------------- 2D shapes


@dataclass(frozen=True, slots=True, init=False)
class Polygon2D:
    """A simple polygon in the plane.

    The boundary is the closed chain of vertices in the given order. The polygon
    must not cross itself; this is not checked.

    Args:
        vertices: Array of shape ``(n, 2)`` with ``n >= 3``. Do not repeat the
            first vertex at the end.

    Raises:
        DimensionError: If ``vertices`` does not have shape ``(n, 2)`` with ``n >= 3``.
        ValueError: If a coordinate is not finite.

    Attributes:
        vertices: The vertices in the given order (read-only array).
    """

    vertices: _Array

    def __init__(self, vertices: ArrayLike) -> None:
        object.__setattr__(self, "vertices", _frozen(_points2d(vertices, "vertices", 3)))

    @property
    def signed_area(self) -> float:
        """Area by the shoelace formula; positive when the vertices run counter-clockwise."""
        x = self.vertices[:, 0]
        y = self.vertices[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    @property
    def area(self) -> float:
        """Unsigned area."""
        return abs(self.signed_area)

    @property
    def orientation(self) -> int:
        """``+1`` if counter-clockwise, ``-1`` if clockwise, ``0`` if degenerate."""
        a = self.signed_area
        scale = float(np.max(np.abs(self.vertices))) ** 2
        if abs(a) <= _REL_TOL * max(scale, np.finfo(float).tiny):
            return 0
        return 1 if a > 0 else -1

    @property
    def perimeter(self) -> float:
        """Length of the closed boundary."""
        edges = np.roll(self.vertices, -1, axis=0) - self.vertices
        return float(np.sum(np.hypot(edges[:, 0], edges[:, 1])))

    @property
    def centroid(self) -> _Array:
        """Centre of area. Raises ``ValueError`` for a degenerate polygon."""
        a = self.signed_area
        if self.orientation == 0:
            raise ValueError("a degenerate polygon has no centroid")
        x = self.vertices[:, 0]
        y = self.vertices[:, 1]
        xn = np.roll(x, -1)
        yn = np.roll(y, -1)
        w = x * yn - xn * y
        return np.array([np.sum((x + xn) * w), np.sum((y + yn) * w)]) / (6.0 * a)

    def contains(self, point: ArrayLike) -> bool:
        """Whether ``point`` lies inside the polygon. Boundary points count as inside."""
        p = _array(point, "point", (2,))
        v = self.vertices
        n = v.shape[0]
        scale = max(float(np.max(np.abs(v))), float(np.max(np.abs(p))), 1e-300)
        inside = False
        for i in range(n):
            a = v[i]
            b = v[(i + 1) % n]
            ab = b - a
            ap = p - a
            cr = ab[0] * ap[1] - ab[1] * ap[0]
            if abs(cr) <= _REL_TOL * scale * scale:
                dt = float(np.dot(ap, ab))
                slack = _REL_TOL * scale * scale
                if -slack <= dt <= float(np.dot(ab, ab)) + slack:
                    return True
            if (a[1] > p[1]) != (b[1] > p[1]):
                x_cross = a[0] + (p[1] - a[1]) * ab[0] / ab[1]
                if p[0] < x_cross:
                    inside = not inside
        return inside


@dataclass(frozen=True, slots=True, init=False)
class Circle:
    """A circle in the plane.

    Args:
        center: Centre, shape ``(2,)``.
        radius: Radius, non-negative.

    Raises:
        DimensionError: If ``center`` does not have shape ``(2,)``.
        ValueError: If ``radius`` is negative or not finite.

    Attributes:
        center: Centre (read-only array).
        radius: Radius.
    """

    center: _Array
    radius: float

    def __init__(self, center: ArrayLike, radius: float) -> None:
        c = _array(center, "center", (2,))
        r = float(radius)
        if not np.isfinite(r) or r < 0.0:
            raise ValueError("radius must be finite and non-negative")
        object.__setattr__(self, "center", _frozen(c))
        object.__setattr__(self, "radius", r)

    def contains(self, point: ArrayLike) -> bool:
        """Whether ``point`` is inside or on the circle (within a relative 1e-12)."""
        p = _array(point, "point", (2,))
        d = float(np.hypot(*(p - self.center)))
        return d <= self.radius * (1.0 + _REL_TOL) + _REL_TOL * max(1.0, float(np.max(np.abs(p))))

    @property
    def area(self) -> float:
        """Area ``pi r^2``."""
        return float(np.pi * self.radius**2)


def convex_hull(points: ArrayLike) -> _Array:
    """Convex hull of a set of 2D points.

    Args:
        points: Array of shape ``(n, 2)`` with ``n >= 1``.

    Returns:
        The hull vertices in counter-clockwise order, shape ``(m, 2)``, starting at
        the lowest-then-leftmost point. Collinear points on hull edges are dropped and
        duplicates are merged. One distinct point gives ``m = 1``. Collinear input
        gives its two end points.

    Raises:
        DimensionError: If ``points`` does not have shape ``(n, 2)`` with ``n >= 1``.
        ValueError: If a coordinate is not finite.

    Example:
        >>> convex_hull([[0, 0], [2, 0], [1, 1], [2, 2], [0, 2]]).tolist()
        [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]

    Reference:
        Andrew, A. M. (1979), "Another efficient algorithm for convex hulls in two
        dimensions", Information Processing Letters 9(5), monotone chain.
    """
    pts = _points2d(points, "points", 1)
    uniq = list(np.unique(pts, axis=0))
    if len(uniq) <= 2:
        out = np.array(uniq)
    else:

        def turn(o: _Array, a: _Array, b: _Array) -> float:
            return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

        lower: list[_Array] = []
        for q in uniq:
            while len(lower) >= 2 and turn(lower[-2], lower[-1], q) <= 0.0:
                lower.pop()
            lower.append(q)
        upper: list[_Array] = []
        for q in reversed(uniq):
            while len(upper) >= 2 and turn(upper[-2], upper[-1], q) <= 0.0:
                upper.pop()
            upper.append(q)
        out = np.array(lower[:-1] + upper[:-1])
    # Start at the lowest, then leftmost, point.
    start = int(np.lexsort((out[:, 0], out[:, 1]))[0])
    return np.roll(out, -start, axis=0)


def _circle_two(a: _Array, b: _Array) -> tuple[_Array, float]:
    return (a + b) / 2.0, float(np.hypot(*(a - b))) / 2.0


def _circle_three(a: _Array, b: _Array, c: _Array) -> tuple[_Array, float]:
    bx, by = b - a
    cx, cy = c - a
    d = 2.0 * (bx * cy - by * cx)
    if abs(d) <= _REL_TOL * max(abs(bx * cy) + abs(by * cx), np.finfo(float).tiny):
        # Collinear: the widest pair gives the circle.
        pairs = [(a, b), (a, c), (b, c)]
        a2, b2 = max(pairs, key=lambda pr: float(np.hypot(*(pr[0] - pr[1]))))
        return _circle_two(a2, b2)
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (cy * b2 - by * c2) / d
    uy = (bx * c2 - cx * b2) / d
    center = a + np.array([ux, uy])
    return center, float(np.hypot(ux, uy))


def smallest_enclosing_circle(points: ArrayLike) -> Circle:
    """Smallest circle that contains every one of a set of 2D points.

    Args:
        points: Array of shape ``(n, 2)`` with ``n >= 1``.

    Returns:
        A frozen :class:`Circle`. The result is unique. One point gives radius 0.

    Raises:
        DimensionError: If ``points`` does not have shape ``(n, 2)`` with ``n >= 1``.
        ValueError: If a coordinate is not finite.

    Example:
        >>> c = smallest_enclosing_circle([[0, 0], [2, 0], [1, 1]])
        >>> c.center.tolist(), c.radius
        ([1.0, 0.0], 1.0)

    Reference:
        Welzl, E. (1991), "Smallest enclosing disks (balls and ellipsoids)", Lecture
        Notes in Computer Science 555, 359-370.
    """
    pts = _points2d(points, "points", 1)
    # The circle is determined by the hull, so reduce to it. The order is fixed and
    # shuffled with a fixed seed, which keeps the result deterministic.
    hull = convex_hull(pts)
    rng = np.random.default_rng(0)
    h = hull[rng.permutation(hull.shape[0])]
    center = h[0].copy()
    radius = 0.0

    def inside(p: _Array) -> bool:
        return Circle(center, radius).contains(p)

    for i in range(1, h.shape[0]):
        if inside(h[i]):
            continue
        center, radius = h[i].copy(), 0.0
        for j in range(i):
            if inside(h[j]):
                continue
            center, radius = _circle_two(h[i], h[j])
            for k in range(j):
                if inside(h[k]):
                    continue
                center, radius = _circle_three(h[i], h[j], h[k])
    return Circle(center, radius)
