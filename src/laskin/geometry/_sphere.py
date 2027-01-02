"""Spherical regions stored as binary space partitioning (BSP) trees.

Points are unit vectors, so poles and the +-180 degree meridian need no special
handling. Every internal node of the tree is a cut along a great circle, given by the
unit normal of its plane. The child on the positive side (``normal . p > 0``) is the
*inside* child and the other is the *outside* child. Leaves are explicit: a leaf is
either the empty region or the full sphere.

Boundary convention: a point within ``1e-12`` of a cut lies on that great circle and is
tested against both children. Regions are therefore closed, and a boundary point belongs
to both a region and its complement.

Union, intersection and difference merge two trees: one tree is walked while the
sphere is divided into convex cells by its cuts, and the other tree is pruned to each
cell at the first tree's leaves. Branches whose cell has no area are dropped, so results
that are empty or the whole sphere come out as explicit leaves.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.errors import DimensionError

__all__ = ["SphericalRegion"]

_Array = NDArray[np.float64]

# Absolute tolerance for a point lying on a great circle, and for unit length.
_ON_CUT_TOL = 1e-12
_UNIT_TOL = 1e-9
# Smallest cross-product length of two neighbouring polygon vertices.
_EDGE_TOL = 1e-12
_MAX_CAP_VERTICES = 1 << 22
# Smallest mean vertex length for a cell to be fanned about its vertex sum.
_FAN_MIN = 1e-3


@dataclass(frozen=True)
class _Leaf:
    full: bool


@dataclass(frozen=True)
class _Cut:
    normal: _Array
    inside: _Node
    outside: _Node


_Node = _Leaf | _Cut


def _test(node: _Node, points: _Array, mask: NDArray[np.bool_], out: NDArray[np.bool_]) -> None:
    """Set ``out`` True where ``points`` selected by ``mask`` lie in ``node``.

    Iterative, since a convex polygon produces a tree as deep as it has edges.
    """
    stack: list[tuple[_Node, NDArray[np.bool_]]] = [(node, mask)]
    while stack:
        current, sel = stack.pop()
        if not sel.any():
            continue
        if isinstance(current, _Leaf):
            if current.full:
                out |= sel
            continue
        side = points @ current.normal
        stack.append((current.inside, sel & (side >= -_ON_CUT_TOL)))
        stack.append((current.outside, sel & (side <= _ON_CUT_TOL)))


def _complement(node: _Node) -> _Node:
    """Swap inside and outside at every leaf, without recursion."""
    result: list[_Node] = []
    # Tasks: ("visit", node) pushes children; ("build", normal) pops two results.
    stack: list[tuple[str, _Node | _Array]] = [("visit", node)]
    while stack:
        kind, item = stack.pop()
        if kind == "visit":
            assert isinstance(item, (_Leaf, _Cut))
            if isinstance(item, _Leaf):
                result.append(_Leaf(not item.full))
            else:
                stack.append(("build", item.normal))
                stack.append(("visit", item.outside))
                stack.append(("visit", item.inside))
        else:
            assert isinstance(item, np.ndarray)
            outside = result.pop()
            inside = result.pop()
            result.append(_Cut(item, inside, outside))
    return result[0]


def _build_polygon(starts: _Array, ends: _Array, normals: _Array) -> _Node:
    """Build the tree of a region bounded by oriented great-circle arcs.

    Each arc has the region on its left, which is the positive side of its normal. A
    node cuts along the first remaining arc, the arcs are sorted to the two sides
    (an arc crossing the cut is split), and an arc-free side is a leaf whose status is
    that of the side of the cutting arc it lies on.
    """
    result: list[_Node] = []
    # Tasks: ("build", (starts, ends, normals)) or ("finish", normal).
    stack: list[tuple[str, object]] = [("build", (starts, ends, normals))]
    while stack:
        kind, item = stack.pop()
        if kind == "leaf":
            result.append(_Leaf(bool(item)))
            continue
        if kind == "finish":
            assert isinstance(item, np.ndarray)
            outside = result.pop()
            inside = result.pop()
            if (
                isinstance(inside, _Leaf)
                and isinstance(outside, _Leaf)
                and inside.full == outside.full
            ):
                result.append(inside)
            else:
                result.append(_Cut(item, inside, outside))
            continue
        assert isinstance(item, tuple)
        a, b, n = item
        cut: _Array = n[0]
        sa = a @ cut
        sb = b @ cut
        pa, na = sa > _ON_CUT_TOL, sa < -_ON_CUT_TOL
        pb, nb = sb > _ON_CUT_TOL, sb < -_ON_CUT_TOL
        cross = (pa & nb) | (na & pb)
        pos = (pa | pb) & ~cross
        neg = (na | nb) & ~cross
        ca, cb, cn = a[cross], b[cross], n[cross]
        csa, csb = sa[cross], sb[cross]
        q = (-csb[:, None] * ca + csa[:, None] * cb) / (csa - csb)[:, None]
        q /= np.linalg.norm(q, axis=1)[:, None]
        first_pos = (csa > 0.0)[:, None]
        pos_a = np.concatenate([a[pos], np.where(first_pos, ca, q)])
        pos_b = np.concatenate([b[pos], np.where(first_pos, q, cb)])
        pos_n = np.concatenate([n[pos], cn])
        neg_a = np.concatenate([a[neg], np.where(first_pos, q, ca)])
        neg_b = np.concatenate([b[neg], np.where(first_pos, cb, q)])
        neg_n = np.concatenate([n[neg], cn])
        stack.append(("finish", cut))
        # Pushed in reverse so the inside child is built first and lands first in result.
        stack.append(("build", (neg_a, neg_b, neg_n)) if len(neg_n) else ("leaf", False))
        stack.append(("build", (pos_a, pos_b, pos_n)) if len(pos_n) else ("leaf", True))
    return result[0]


@dataclass(frozen=True)
class _Cell:
    """A convex cell of the sphere cut out by the great circles above a tree node.

    ``ring`` holds the vertices of the convex spherical polygon, or is ``None`` for the
    whole sphere. ``centroid`` is a point inside the cell, used only to tell which side
    of a great circle a hemisphere cell lies on.
    """

    ring: _Array | None
    centroid: _Array


_WHOLE = _Cell(None, np.array([0.0, 0.0, 1.0]))


def _cross(a: _Array, b: _Array) -> _Array:
    """Cross product of two 3-vectors, without the overhead of ``np.cross``."""
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    )


def _clip(cell: _Cell, normal: _Array, sign: float) -> _Cell | None:
    """Clip a cell to the side ``sign * normal . p >= 0``; ``None`` if nothing is left.

    A cell without interior (zero area) counts as empty, so a combined tree never keeps
    a branch that holds no area. Sides are decided with the ``_ON_CUT_TOL`` tolerance.
    """
    if cell.ring is None:
        axis: _Array = sign * normal
        helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = helper - (helper @ axis) * axis
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        return _Cell(np.array([u, v, -u, -v]), axis)
    ring = cell.ring
    s = sign * (ring @ normal)
    if s.max() <= _ON_CUT_TOL:
        if s.min() < -_ON_CUT_TOL:
            return None
        # Every vertex lies on the circle, so the cell is the hemisphere it bounds.
        return cell if sign * float(cell.centroid @ normal) > _ON_CUT_TOL else None
    if s.min() >= -_ON_CUT_TOL:
        return cell
    # The ring is counter-clockwise with every edge at most 90 degrees. Keep the vertices
    # on the chosen side, each followed by the point where its edge crosses the circle.
    count = ring.shape[0]
    nxt = np.roll(s, -1)
    crossing = ((s > _ON_CUT_TOL) & (nxt < -_ON_CUT_TOL)) | (
        (s < -_ON_CUT_TOL) & (nxt > _ON_CUT_TOL)
    )
    idx = np.nonzero(crossing)[0]
    items = np.empty((count, 2, 3))
    items[:, 0] = ring
    following = ring[(idx + 1) % count]
    q = (s[idx, None] * following - nxt[idx, None] * ring[idx]) / (s[idx] - nxt[idx])[:, None]
    items[idx, 1] = q / np.sqrt(np.einsum("ij,ij->i", q, q))[:, None]
    keep = np.zeros((count, 2), dtype=np.bool_)
    keep[:, 0] = s >= -_ON_CUT_TOL
    keep[idx, 1] = True
    on = np.ones((count, 2), dtype=np.bool_)
    on[:, 0] = s <= _ON_CUT_TOL
    pts: _Array = items[keep]
    on_circle = on[keep]
    # Drop repeated points, which appear when a crossing lands on a vertex.
    gap = pts - np.roll(pts, -1, axis=0)
    distinct = np.einsum("ij,ij->i", gap, gap) >= _EDGE_TOL * _EDGE_TOL
    pts, on_circle = pts[distinct], on_circle[distinct]
    if pts.shape[0] < 3:
        return None
    # Edges between two points on the circle run along it and may be up to 180 degrees
    # long, so split them into pieces of at most 90 degrees.
    along = np.nonzero(on_circle & np.roll(on_circle, -1))[0]
    if along.size:
        side: _Array = sign * normal
        pieces: list[_Array] = []
        start = 0
        for i in along.tolist():
            a, b = pts[i], pts[(i + 1) % pts.shape[0]]
            theta = math.atan2(float(side @ _cross(a, b)), float(a @ b))
            if theta < 0.0:
                theta += 2.0 * math.pi
            parts = math.ceil(theta / (0.5 * math.pi) - 1e-12)
            if parts > 1:
                angles = theta * np.arange(1, parts) / parts
                turn = _cross(side, a)
                pieces.append(pts[start : i + 1])
                pieces.append(np.outer(np.cos(angles), a) + np.outer(np.sin(angles), turn))
                start = i + 1
        if pieces:
            pieces.append(pts[start:])
            pts = np.concatenate(pieces)
    clipped = pts
    total = clipped.sum(axis=0)
    length = float(np.linalg.norm(total))
    centroid = total / length if length > 1e-9 else cell.centroid
    return _Cell(clipped, centroid)


def _split(cell: _Cell, normal: _Array) -> tuple[_Cell | None, _Cell | None]:
    """Return the parts of a cell on the positive and negative sides of a great circle."""
    if cell.ring is not None:
        # Fast path for the common case of a cell wholly on one side.
        s = cell.ring @ normal
        low, high = float(s.min()), float(s.max())
        if low >= -_ON_CUT_TOL and high > _ON_CUT_TOL:
            return cell, None
        if high <= _ON_CUT_TOL and low < -_ON_CUT_TOL:
            return None, cell
    return _clip(cell, normal, 1.0), _clip(cell, normal, -1.0)


def _combine(a: _Node, b: _Node, union: bool) -> _Node:
    """Merge two trees into the tree of their union or intersection.

    ``a`` is walked and at each of its cuts the space is divided, so ``b`` is split by
    the great circles of ``a``. Each cell tracks the region bounded by the cuts walked so
    far, which lets a branch of ``b`` that cannot meet the cell be dropped. When ``a``
    ends in a leaf, that leaf either decides the result (full for a union, empty for an
    intersection) or hands over the pruned remainder of ``b``. Iterative, since trees
    of convex polygons are as deep as they have edges.
    """
    result: list[_Node] = []
    # Tasks: ("merge", (a, b, cell)), ("prune", (b, cell)) or ("finish", normal).
    stack: list[tuple[str, object]] = [("merge", (a, b, _WHOLE))]
    while stack:
        kind, item = stack.pop()
        if kind == "finish":
            assert isinstance(item, np.ndarray)
            outside = result.pop()
            inside = result.pop()
            if (
                isinstance(inside, _Leaf)
                and isinstance(outside, _Leaf)
                and inside.full == outside.full
            ):
                result.append(inside)
            else:
                result.append(_Cut(item, inside, outside))
            continue
        if kind == "prune":
            assert isinstance(item, tuple)
            node, cell = item
            if isinstance(node, _Leaf):
                result.append(node)
                continue
            plus, minus = _split(cell, node.normal)
            if plus is not None and minus is not None:
                stack.append(("finish", node.normal))
                stack.append(("prune", (node.outside, minus)))
                stack.append(("prune", (node.inside, plus)))
            elif plus is not None:
                stack.append(("prune", (node.inside, plus)))
            elif minus is not None:
                stack.append(("prune", (node.outside, minus)))
            else:
                # A feasible cell always has a side with area; this one has none.
                result.append(_Leaf(False))
            continue
        assert isinstance(item, tuple)
        na, nb, cell = item
        if isinstance(na, _Leaf):
            if na.full == union:
                result.append(na)
            else:
                stack.append(("prune", (nb, cell)))
            continue
        if isinstance(nb, _Leaf):
            result.append(nb if nb.full == union else na)
            continue
        plus, minus = _split(cell, na.normal)
        if plus is not None and minus is not None:
            stack.append(("finish", na.normal))
            stack.append(("merge", (na.outside, nb, minus)))
            stack.append(("merge", (na.inside, nb, plus)))
        elif plus is not None:
            stack.append(("merge", (na.inside, nb, plus)))
        elif minus is not None:
            stack.append(("merge", (na.outside, nb, minus)))
        else:
            result.append(_Leaf(False))
    return result[0]


def _leaf_cells(root: _Node) -> Iterator[tuple[bool, _Array]]:
    """Yield ``(full, ring)`` for every leaf of the tree that has area.

    The ring is the convex spherical polygon of the leaf, counter-clockwise seen from
    outside. A tree that is a single leaf yields nothing, since its cell is the whole
    sphere and has no ring. Iterative, with one cell clipped per tree node.
    """
    stack: list[tuple[_Node, _Cell]] = [(root, _WHOLE)]
    while stack:
        node, cell = stack.pop()
        if isinstance(node, _Leaf):
            if cell.ring is not None:
                yield node.full, cell.ring
            continue
        plus, minus = _split(cell, node.normal)
        if minus is not None:
            stack.append((node.outside, minus))
        if plus is not None:
            stack.append((node.inside, plus))


def _cell_excess(ring: _Array) -> float:
    """Area of a convex spherical polygon.

    A cell that lies well inside a hemisphere is split into triangles that share an
    interior point, and each triangle area comes from the arctangent formula of Van
    Oosterom and Strackee. Every term is well conditioned, including triangles on a very
    short edge, so rounding in the vertices moves the area by about the same amount.
    A cell near a full hemisphere has no reliable interior point from its vertices and
    uses the Gauss-Bonnet theorem instead: ``2 pi`` minus the turning angles at the
    vertices. Every turn of a convex polygon lies in ``[0, pi]``, so the absolute value
    of the signed angle is used, which keeps a straight vertex or a needle stable.
    """
    total = ring.sum(axis=0)
    length = float(np.linalg.norm(total))
    if length > _FAN_MIN * ring.shape[0]:
        centre = total / length
        nxt = np.roll(ring, -1, axis=0)
        numerator = np.abs(np.einsum("j,ij->i", centre, np.cross(ring, nxt)))
        denominator = (
            1.0
            + ring @ centre
            + nxt @ centre
            + np.einsum("ij,ij->i", ring, nxt)
        )
        return 2.0 * float(np.sum(np.arctan2(numerator, denominator)))
    prev = np.roll(ring, 1, axis=0)
    nxt = np.roll(ring, -1, axis=0)
    t1 = prev - np.einsum("ij,ij->i", prev, ring)[:, None] * ring
    t2 = nxt - np.einsum("ij,ij->i", nxt, ring)[:, None] * ring
    sine = np.einsum("ij,ij->i", ring, np.cross(t2, t1))
    cosine = np.einsum("ij,ij->i", t2, t1)
    angles = np.abs(np.arctan2(sine, cosine))
    return 2.0 * math.pi + float(np.sum(angles - math.pi))


_TWO_PI = 2.0 * math.pi
_MIN_PIECE = 1e-12
_KEY_SCALE = 1e7


@dataclass(frozen=True)
class _Boundary:
    """Boundary arcs: piece ``i`` runs on the great circle with unit normal ``g[i]``.

    The arc goes counter-clockwise about ``g[i]`` from angle ``lo[i]`` to ``hi[i]``,
    measured from ``u[i]`` towards ``v[i]``, where ``u, v, g`` is a right-handed basis.
    """

    g: _Array
    u: _Array
    v: _Array
    lo: _Array
    hi: _Array


def _overlaps(lo_a: _Array, hi_a: _Array, lo_b: _Array, hi_b: _Array) -> tuple[_Array, _Array]:
    """Intersections of every interval of A with every interval of B, longer than 1e-12."""
    if lo_a.size == 0 or lo_b.size == 0:
        return np.empty(0), np.empty(0)
    los: list[_Array] = []
    his: list[_Array] = []
    step = max(1, 1_000_000 // lo_a.size)
    for start in range(0, lo_b.size, step):
        lb = lo_b[start : start + step, None]
        hb = hi_b[start : start + step, None]
        lo = np.maximum(lo_a[None, :], lb)
        hi = np.minimum(hi_a[None, :], hb)
        good = hi - lo > _MIN_PIECE
        los.append(lo[good])
        his.append(hi[good])
    return np.concatenate(los), np.concatenate(his)


def _boundary(root: _Node) -> _Boundary:
    """Find the arcs where the region is on one side and its complement on the other.

    The leaf cells tile the sphere. Each ring edge lies on a great circle and is seen
    from one side by its own cell. Edges are grouped by circle, laid out as intervals of
    angle about the circle, and a stretch is boundary where a full cell on one side meets
    an empty cell on the other. The cost is linear in the number of edges, apart from the
    small pairwise overlap test within one circle.
    """
    starts: list[_Array] = []
    ends: list[_Array] = []
    states: list[NDArray[np.bool_]] = []
    for full, ring in _leaf_cells(root):
        starts.append(ring)
        ends.append(np.roll(ring, -1, axis=0))
        states.append(np.full(ring.shape[0], full, dtype=np.bool_))
    none = _Boundary(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)), np.empty(0), np.empty(0))
    if not starts:
        return none
    a = np.concatenate(starts)
    b = np.concatenate(ends)
    full_edge = np.concatenate(states)
    cross = np.cross(a, b)
    norm = np.linalg.norm(cross, axis=1)
    keep = norm > _EDGE_TOL
    a, b, full_edge, cross, norm = a[keep], b[keep], full_edge[keep], cross[keep], norm[keep]
    if a.shape[0] == 0:
        return none
    n = cross / norm[:, None]
    span = np.arctan2(norm, np.einsum("ij,ij->i", a, b))
    # A sign-free key of the circle: the entries of n n^T, rounded.
    outer = np.stack(
        [
            n[:, 0] * n[:, 0],
            n[:, 0] * n[:, 1],
            n[:, 0] * n[:, 2],
            n[:, 1] * n[:, 1],
            n[:, 1] * n[:, 2],
            n[:, 2] * n[:, 2],
        ],
        axis=1,
    )
    key = np.rint(_KEY_SCALE * outer).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    group: NDArray[np.intp] = inverse.reshape(-1)
    g = n[first]
    helper = np.zeros_like(g)
    helper[np.arange(g.shape[0]), np.where(np.abs(g[:, 0]) < 0.9, 0, 1)] = 1.0
    u = helper - np.einsum("ij,ij->i", helper, g)[:, None] * g
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(g, u)
    ue, ve = u[group], v[group]
    plus = np.einsum("ij,ij->i", n, g[group]) > 0.0
    theta_a = np.arctan2(np.einsum("ij,ij->i", a, ve), np.einsum("ij,ij->i", a, ue))
    theta_b = np.arctan2(np.einsum("ij,ij->i", b, ve), np.einsum("ij,ij->i", b, ue))
    lo = np.mod(np.where(plus, theta_a, theta_b), _TWO_PI)
    hi = lo + span
    # Split the intervals that run past 2 pi.
    wrap = hi > _TWO_PI
    lo = np.concatenate([lo, np.zeros(int(wrap.sum()))])
    hi = np.concatenate([np.minimum(hi, _TWO_PI), hi[wrap] - _TWO_PI])
    group = np.concatenate([group, group[wrap]])
    plus = np.concatenate([plus, plus[wrap]])
    full_edge = np.concatenate([full_edge, full_edge[wrap]])
    order = np.argsort(group, kind="stable")
    group = group[order]
    lo = lo[order]
    hi = hi[order]
    plus = plus[order]
    full_edge = full_edge[order]
    bounds = np.searchsorted(group, np.arange(g.shape[0] + 1))
    out_lo: list[_Array] = []
    out_hi: list[_Array] = []
    out_group: list[NDArray[np.intp]] = []
    for gid in range(g.shape[0]):
        sl = slice(int(bounds[gid]), int(bounds[gid + 1]))
        p, f, lo_g, hi_g = plus[sl], full_edge[sl], lo[sl], hi[sl]
        for one, other in ((p & f, ~p & ~f), (p & ~f, ~p & f)):
            if one.any() and other.any():
                ol, oh = _overlaps(lo_g[one], hi_g[one], lo_g[other], hi_g[other])
                if ol.size:
                    out_lo.append(ol)
                    out_hi.append(oh)
                    out_group.append(np.full(ol.size, gid, dtype=np.intp))
    if not out_lo:
        return none
    pick = np.concatenate(out_group)
    return _Boundary(g[pick], u[pick], v[pick], np.concatenate(out_lo), np.concatenate(out_hi))


def _distance_to_arcs(points: _Array, arcs: _Boundary) -> _Array:
    """Smallest angle in radians from each point to the boundary arcs."""
    count = arcs.lo.size
    start_pts = np.cos(arcs.lo)[:, None] * arcs.u + np.sin(arcs.lo)[:, None] * arcs.v
    end_pts = np.cos(arcs.hi)[:, None] * arcs.u + np.sin(arcs.hi)[:, None] * arcs.v
    width = arcs.hi - arcs.lo
    out = np.empty(points.shape[0])
    step = max(1, 200_000 // count)
    for begin in range(0, points.shape[0], step):
        p = points[begin : begin + step]
        pu, pv, pw = p @ arcs.u.T, p @ arcs.v.T, p @ arcs.g.T
        circle = np.arctan2(np.abs(pw), np.hypot(pu, pv))
        within = np.mod(np.arctan2(pv, pu) - arcs.lo[None, :], _TWO_PI) <= width[None, :]
        best = np.where(within, circle, np.inf).min(axis=1)
        for corner in (start_pts, end_pts):
            chord = np.linalg.norm(p[:, None, :] - corner[None, :, :], axis=2)
            best = np.minimum(best, (2.0 * np.arcsin(np.minimum(chord / 2.0, 1.0))).min(axis=1))
        out[begin : begin + step] = best
    return out


def _unit_points(points: ArrayLike) -> _Array:
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("points must be numeric") from exc
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise DimensionError((3,), arr.shape, context="points")
    if not np.all(np.isfinite(arr)):
        raise ValueError("points must be finite")
    if np.any(np.abs(np.linalg.norm(arr, axis=-1) - 1.0) > _UNIT_TOL):
        raise ValueError("points must be unit vectors")
    return arr


def _unit_normal(value: ArrayLike) -> _Array:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("normal must be numeric") from exc
    if arr.shape != (3,):
        raise DimensionError((3,), arr.shape, context="normal")
    if not np.all(np.isfinite(arr)):
        raise ValueError("normal must be finite")
    n = float(np.linalg.norm(arr))
    if n == 0.0:
        raise ValueError("normal must not be the zero vector")
    unit: _Array = arr / n
    unit.setflags(write=False)
    return unit


def _ring(value: ArrayLike, name: str) -> _Array:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 3:
        raise DimensionError((3, 3), arr.shape, context=name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.abs(np.linalg.norm(arr, axis=1) - 1.0) > _UNIT_TOL):
        raise ValueError(f"{name} must be unit vectors")
    return arr


def _as_region(value: object) -> SphericalRegion:
    if not isinstance(value, SphericalRegion):
        raise TypeError(f"other must be a SphericalRegion, got {type(value).__name__}")
    return value


class SphericalRegion:
    """A region of the unit sphere, stored as a great-circle BSP tree.

    Build regions with :meth:`empty`, :meth:`full`, :meth:`half_space` and
    :meth:`cut`. The empty and full regions are stored explicitly, since they have no
    boundary. Instances are immutable.

    Example:
        >>> north = SphericalRegion.half_space([0.0, 0.0, 1.0])
        >>> bool(north.contains([0.0, 0.0, 1.0]))
        True
        >>> bool(north.complement().contains([0.0, 0.0, 1.0]))
        False
    """

    __slots__ = ("_cap", "_root")

    def __init__(self, root: _Node, cap: tuple[_Array, float] | None = None) -> None:
        self._root = root
        # Exact axis and half-angle while the region is an unmodified cap.
        self._cap = cap

    @classmethod
    def empty(cls) -> SphericalRegion:
        """Return the empty region, which contains no point.

        Returns:
            The empty region.

        Raises:
            None: This constructor does not fail.

        Example:
            >>> SphericalRegion.empty().is_empty
            True

        Reference:
            Hipparchus ``SphericalPolygonsSet`` (empty set).
        """
        return cls(_Leaf(False))

    @classmethod
    def full(cls) -> SphericalRegion:
        """Return the region covering the whole sphere.

        Returns:
            The full region.

        Raises:
            None: This constructor does not fail.

        Example:
            >>> SphericalRegion.full().is_full
            True

        Reference:
            Hipparchus ``SphericalPolygonsSet`` (whole sphere).
        """
        return cls(_Leaf(True))

    @classmethod
    def half_space(cls, normal: ArrayLike) -> SphericalRegion:
        """Return the hemisphere of points ``p`` with ``normal . p >= 0``.

        Args:
            normal: Vector of shape ``(3,)`` normal to the bounding great circle. It
                need not have unit length but must not be zero.

        Returns:
            The hemisphere that ``normal`` points into.

        Raises:
            DimensionError: If ``normal`` does not have shape ``(3,)``.
            ValueError: If ``normal`` is zero or not finite.

        Example:
            >>> SphericalRegion.half_space([0.0, 0.0, 2.0]).is_full
            False

        Reference:
            Binary space partitioning with great-circle cuts (Hipparchus ``S2Point``
            circles).
        """
        return cls.cut(normal, cls.full(), cls.empty())

    @classmethod
    def cut(
        cls, normal: ArrayLike, inside: SphericalRegion, outside: SphericalRegion
    ) -> SphericalRegion:
        """Split the sphere along a great circle and choose a region for each side.

        Args:
            normal: Vector of shape ``(3,)`` normal to the great circle. It must not be
                zero.
            inside: Region used where ``normal . p > 0``.
            outside: Region used where ``normal . p < 0``.

        Returns:
            The combined region. If both sides are the same explicit empty or full
            region, the cut is dropped.

        Raises:
            DimensionError: If ``normal`` does not have shape ``(3,)``.
            ValueError: If ``normal`` is zero or not finite.

        Example:
            >>> x = [1.0, 0.0, 0.0]
            >>> SphericalRegion.cut(x, SphericalRegion.full(), SphericalRegion.full()).is_full
            True

        Reference:
            Binary space partitioning with great-circle cuts.
        """
        unit = _unit_normal(normal)
        a, b = inside._root, outside._root
        if isinstance(a, _Leaf) and isinstance(b, _Leaf) and a.full == b.full:
            return cls(a)
        return cls(_Cut(unit, a, b))

    @classmethod
    def polygon(
        cls, vertices: ArrayLike, *, holes: Sequence[ArrayLike] = ()
    ) -> SphericalRegion:
        """Return the region bounded by great-circle arcs, with the interior on the left.

        Args:
            vertices: Unit vectors of shape ``(n, 3)`` with ``n >= 3``, in order along the
                boundary. Do not repeat the first vertex. The interior is on the left when
                the sphere is seen from outside, so counter-clockwise order encloses the
                smaller side and clockwise order the larger side. A polygon may contain a
                pole, cross the +-180 degree meridian or exceed a hemisphere.
            holes: Rings of the same form. Give each hole in the ordinary
                counter-clockwise order around the area it removes.

        Returns:
            The polygonal region.

        Raises:
            DimensionError: If a ring does not have shape ``(n, 3)`` with ``n >= 3``.
            ValueError: If a vertex is not finite or not of unit length, or two
                neighbouring vertices coincide or are antipodal.

        Example:
            >>> tri = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            >>> bool(SphericalRegion.polygon(tri).contains([0.577350269, 0.577350269, 0.577350269]))
            True

        Reference:
            Binary space partitioning of great-circle arcs (Hipparchus
            ``SphericalPolygonsSet``).
        """
        starts: list[_Array] = []
        ends: list[_Array] = []
        for index, ring in enumerate([vertices, *holes]):
            pts = _ring(ring, "vertices" if index == 0 else "holes")
            if index > 0:
                pts = pts[::-1]
            starts.append(pts)
            ends.append(np.roll(pts, -1, axis=0))
        a = np.concatenate(starts)
        b = np.concatenate(ends)
        n = np.cross(a, b)
        length = np.linalg.norm(n, axis=1)
        if np.any(length < _EDGE_TOL):
            raise ValueError("neighbouring vertices must be distinct and not antipodal")
        return cls(_build_polygon(a, b, n / length[:, None]))

    @classmethod
    def cap(
        cls, axis: ArrayLike, half_angle: float, *, max_error: float = 1e-6
    ) -> SphericalRegion:
        """Return the cap of points within ``half_angle`` radians of ``axis``.

        The cap keeps its exact axis and angle, which it uses for point tests while it is
        unmodified. Its boundary tree is a polygon inscribed in the circle, with every
        boundary point within ``max_error`` radians of the true circle.

        Args:
            axis: Vector of shape ``(3,)`` at the centre of the cap. It need not have
                unit length but must not be zero.
            half_angle: Angular radius in radians, ``0 < half_angle <= pi``.
            max_error: Largest angular distance in radians between the polygon and the
                circle. Must be positive.

        Returns:
            The cap. A half-angle of ``pi`` gives the full sphere.

        Raises:
            DimensionError: If ``axis`` does not have shape ``(3,)``.
            ValueError: If ``axis`` is zero or not finite, ``half_angle`` is outside
                ``(0, pi]``, or ``max_error`` is not positive.

        Example:
            >>> bool(SphericalRegion.cap([0.0, 0.0, 1.0], 0.5).contains([0.0, 0.0, 1.0]))
            True

        Reference:
            Inscribed regular polygon of a small circle; the largest angular gap is at
            each edge midpoint, ``alpha - atan2(sin(alpha) cos(pi/n), cos(alpha))``.
        """
        unit = _unit_normal(axis)
        if not math.isfinite(half_angle) or not 0.0 < half_angle <= math.pi:
            raise ValueError("half_angle must be in (0, pi]")
        if not math.isfinite(max_error) or max_error <= 0.0:
            raise ValueError("max_error must be positive")
        if half_angle == math.pi:
            return cls.full()
        sin_a, cos_a = math.sin(half_angle), math.cos(half_angle)
        count = 3
        while count < _MAX_CAP_VERTICES:
            step = math.pi / count  # half the azimuth step 2 pi / count
            if abs(half_angle - math.atan2(sin_a * math.cos(step), cos_a)) <= max_error:
                break
            count *= 2
        else:
            raise ValueError("max_error is too small for this cap")
        # Refine by bisection between count/2 and count.
        low, high = max(3, count // 2), count
        while low < high:
            mid = (low + high) // 2
            if abs(half_angle - math.atan2(sin_a * math.cos(math.pi / mid), cos_a)) <= max_error:
                high = mid
            else:
                low = mid + 1
        count = low
        helper = np.array([1.0, 0.0, 0.0]) if abs(unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = helper - (helper @ unit) * unit
        u /= np.linalg.norm(u)
        v = np.cross(unit, u)
        phi = 2.0 * math.pi * np.arange(count) / count
        ring = cos_a * unit + sin_a * (np.outer(np.cos(phi), u) + np.outer(np.sin(phi), v))
        region = cls.polygon(ring)
        return cls(region._root, (unit, half_angle))

    @property
    def is_empty(self) -> bool:
        """True if this is the explicit empty region."""
        return isinstance(self._root, _Leaf) and not self._root.full

    @property
    def is_full(self) -> bool:
        """True if this is the explicit full-sphere region."""
        return isinstance(self._root, _Leaf) and self._root.full

    def complement(self) -> SphericalRegion:
        """Return the region of all points not in this one.

        Returns:
            The complement, which shares the same cuts with inside and outside swapped.

        Raises:
            None: This method does not fail.

        Example:
            >>> SphericalRegion.full().complement().is_empty
            True

        Reference:
            Binary space partitioning trees (leaf exchange).
        """
        if self._cap is not None:
            axis, angle = self._cap
            flipped: _Array = -axis
            flipped.setflags(write=False)
            return SphericalRegion(_complement(self._root), (flipped, math.pi - angle))
        return SphericalRegion(_complement(self._root))

    def union(self, other: SphericalRegion) -> SphericalRegion:
        """Return the region of points in this region or in ``other``.

        Args:
            other: The region to merge in.

        Returns:
            The union. The trees are merged by splitting ``other`` along the great-circle
            cuts of this region, so the result is a polygon-style tree even when an
            operand is a cap: the exact axis and angle of a cap are not kept. The result
            is the explicit full region if nothing is left outside it.

        Raises:
            TypeError: If ``other`` is not a :class:`SphericalRegion`.

        Example:
            >>> north = SphericalRegion.half_space([0.0, 0.0, 1.0])
            >>> north.union(north.complement()).is_full
            True

        Reference:
            Naylor, Amanatides and Thibault, "Merging BSP trees yields polyhedral set
            operations" (1990).
        """
        return SphericalRegion(_combine(self._root, _as_region(other)._root, True))

    def intersection(self, other: SphericalRegion) -> SphericalRegion:
        """Return the region of points in both this region and ``other``.

        Args:
            other: The region to intersect with.

        Returns:
            The intersection, as a merged tree without cap information. It is the
            explicit empty region if the two do not overlap.

        Raises:
            TypeError: If ``other`` is not a :class:`SphericalRegion`.

        Example:
            >>> north = SphericalRegion.half_space([0.0, 0.0, 1.0])
            >>> north.intersection(north.complement()).is_empty
            True

        Reference:
            Naylor, Amanatides and Thibault, "Merging BSP trees yields polyhedral set
            operations" (1990).
        """
        return SphericalRegion(_combine(self._root, _as_region(other)._root, False))

    def difference(self, other: SphericalRegion) -> SphericalRegion:
        """Return the region of points in this region but not in ``other``.

        Args:
            other: The region to remove.

        Returns:
            The difference, computed as the intersection with the complement of ``other``.

        Raises:
            TypeError: If ``other`` is not a :class:`SphericalRegion`.

        Example:
            >>> north = SphericalRegion.half_space([0.0, 0.0, 1.0])
            >>> north.difference(north).is_empty
            True

        Reference:
            Naylor, Amanatides and Thibault, "Merging BSP trees yields polyhedral set
            operations" (1990).
        """
        removed = _complement(_as_region(other)._root)
        return SphericalRegion(_combine(self._root, removed, False))

    def contains(self, points: ArrayLike) -> NDArray[np.bool_]:
        """Test whether unit vectors lie in the region.

        Args:
            points: Unit vectors of shape ``(..., 3)``. Each must have unit length
                within 1e-9.

        Returns:
            Boolean array of shape ``(...)``. Points on a boundary great circle count as
            inside.

        Raises:
            DimensionError: If the last axis of ``points`` is not 3.
            ValueError: If a point is not finite or not of unit length.

        Example:
            >>> SphericalRegion.half_space([0.0, 0.0, 1.0]).contains([[0.0, 0.0, -1.0]]).tolist()
            [False]

        Reference:
            Binary space partitioning point location.
        """
        arr = _unit_points(points)
        flat = arr.reshape(-1, 3)
        if self._cap is not None:
            axis, angle = self._cap
            return np.asarray(
                (flat @ axis >= math.cos(angle) - _ON_CUT_TOL).reshape(arr.shape[:-1]),
                dtype=np.bool_,
            )
        out = np.zeros(flat.shape[0], dtype=np.bool_)
        _test(self._root, flat, np.ones(flat.shape[0], dtype=np.bool_), out)
        return out.reshape(arr.shape[:-1])

    @property
    def area(self) -> float:
        """Area of the region in steradians, from 0 (empty) to ``4 pi`` (full).

        An unmodified cap uses the exact formula ``2 pi (1 - cos(half_angle))``. Any other
        region sums the area of its convex leaf cells, each by the Gauss-Bonnet theorem.
        """
        if self._cap is not None:
            return 2.0 * math.pi * (1.0 - math.cos(self._cap[1]))
        if isinstance(self._root, _Leaf):
            return 4.0 * math.pi if self._root.full else 0.0
        return math.fsum(_cell_excess(ring) for full, ring in _leaf_cells(self._root) if full)

    @property
    def boundary_length(self) -> float:
        """Total length of the region boundary in radians on the unit sphere.

        An unmodified cap uses the exact circle length ``2 pi sin(half_angle)``. The empty
        and full regions have no boundary and give 0.
        """
        if self._cap is not None:
            return 2.0 * math.pi * math.sin(self._cap[1])
        if isinstance(self._root, _Leaf):
            return 0.0
        arcs = _boundary(self._root)
        return float(np.sum(arcs.hi - arcs.lo))

    def distance_to_boundary(self, points: ArrayLike) -> NDArray[np.float64]:
        """Signed angular distance from points to the region boundary.

        Args:
            points: Unit vectors of shape ``(..., 3)``. Each must have unit length
                within 1e-9.

        Returns:
            Array of shape ``(...)`` with the great-circle distance in radians to the
            nearest boundary point. It is negative for points inside the region (on the
            boundary it is zero). The empty region gives ``+inf`` and the full region
            ``-inf``, since neither has a boundary.

        Raises:
            DimensionError: If the last axis of ``points`` is not 3.
            ValueError: If a point is not finite or not of unit length.

        Example:
            >>> north = SphericalRegion.half_space([0.0, 0.0, 1.0])
            >>> round(float(north.distance_to_boundary([0.0, 0.0, 1.0])), 6)
            -1.570796

        Reference:
            Distance from a point to a great-circle arc: perpendicular distance when the
            projection falls on the arc, otherwise the distance to the nearer end.
        """
        arr = _unit_points(points)
        flat = arr.reshape(-1, 3)
        shape = arr.shape[:-1]
        if isinstance(self._root, _Leaf):
            return np.full(shape, -np.inf if self._root.full else np.inf)
        if self._cap is not None:
            axis, angle = self._cap
            cross = np.linalg.norm(np.cross(flat, axis), axis=1)
            cap_dist = np.arctan2(cross, flat @ axis) - angle
            return np.asarray(cap_dist.reshape(shape), dtype=np.float64)
        dist = _distance_to_arcs(flat, _boundary(self._root))
        inside = self.contains(flat)
        return np.asarray(np.where(inside, -dist, dist).reshape(shape), dtype=np.float64)

    def __repr__(self) -> str:
        if isinstance(self._root, _Leaf):
            return f"SphericalRegion({'full' if self._root.full else 'empty'})"
        return "SphericalRegion(<tree>)"
