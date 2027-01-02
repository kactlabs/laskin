"""Property 11: spherical areas are consistent.
**Property 11: Spherical areas are consistent.**
**Validates: Requirements 11.3, 11.4, 11.5**
For any regions A and B, ``area(A) + area(B) = area(A | B) + area(A & B)`` within 1e-9 sr, and
``area(A) + area(~A) = 4 pi`` within the same tolerance.
Generators and tolerances
-------------------------
Regions are star-shaped polygons around a random centre. The centre may be anywhere, including
the poles and the +-180 degree meridian. Vertices sit at jittered azimuths and random angular
radii up to 1.4 rad, so clockwise rings exceed a hemisphere. Some polygons get a hole, and
others are caps in polygon form (``cap(...).intersection(full)``), because a raw cap keeps its
exact area and satisfies the identity only to about ``max_error``. Half-spaces are included as
well. The cap ``max_error`` is coarse (0.05) to keep the polygons small. The tolerance is the
required 1e-9 sr.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from laskin.geometry import SphericalRegion

Array = NDArray[np.float64]

_SETTINGS = settings(max_examples=150, deadline=None)
_TOL = 1e-9
_COARSE = 0.05

_unit = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)


@st.composite
def _centres(draw: st.DrawFn) -> Array:
    """Unit vector, with poles and the antimeridian sampled often."""
    kind = draw(st.sampled_from(["any", "pole", "antimeridian"]))
    if kind == "pole":
        return np.array([0.0, 0.0, draw(st.sampled_from([-1.0, 1.0]))])
    if kind == "antimeridian":
        lat = draw(st.floats(min_value=-1.4, max_value=1.4))
        return np.array([-math.cos(lat), 0.0, math.sin(lat)])
    vec = np.array([draw(_unit), draw(_unit), draw(_unit)])
    norm = float(np.linalg.norm(vec))
    if norm < 1e-3:
        return np.array([1.0, 0.0, 0.0])
    return vec / norm


def _frame(centre: Array) -> tuple[Array, Array]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(centre[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = helper - (helper @ centre) * centre
    u /= np.linalg.norm(u)
    return u, np.cross(centre, u)


def _ring(centre: Array, azimuths: Array, radii: Array) -> Array:
    u, v = _frame(centre)
    return np.cos(radii)[:, None] * centre + np.sin(radii)[:, None] * (
        np.cos(azimuths)[:, None] * u + np.sin(azimuths)[:, None] * v
    )


@st.composite
def _polygons(draw: st.DrawFn) -> SphericalRegion:
    centre = draw(_centres())
    n = draw(st.integers(min_value=3, max_value=6))
    step = 2.0 * math.pi / n
    jitter = draw(st.lists(st.floats(-0.3, 0.3), min_size=n, max_size=n))
    azimuths = step * (np.arange(n) + np.array(jitter))
    radii = np.array(draw(st.lists(st.floats(0.2, 1.4), min_size=n, max_size=n)))
    ring = _ring(centre, azimuths, radii)
    if draw(st.booleans()):
        # Clockwise: the interior is the larger side, often more than a hemisphere.
        return SphericalRegion.polygon(ring[::-1])
    if draw(st.booleans()):
        hole_radius = 0.4 * float(radii.min())
        hole = _ring(centre, step * np.arange(4) / 4 * n, np.full(4, hole_radius))
        return SphericalRegion.polygon(ring, holes=[hole])
    return SphericalRegion.polygon(ring)


@st.composite
def _caps(draw: st.DrawFn) -> SphericalRegion:
    axis = draw(_centres())
    half_angle = draw(st.floats(min_value=0.2, max_value=3.0))
    cap = SphericalRegion.cap(axis, half_angle, max_error=_COARSE)
    # The polygon form: a raw cap's exact area differs from its polygon by about max_error.
    return cap.intersection(SphericalRegion.full())


@st.composite
def _half_spaces(draw: st.DrawFn) -> SphericalRegion:
    return SphericalRegion.half_space(draw(_centres()))


_regions = st.one_of(_polygons(), _polygons(), _caps(), _half_spaces())


# Feature: laskin, Property 11
@pytest.mark.req("11.3", "11.4")
@_SETTINGS
@given(a=_regions, b=_regions)
def test_union_and_intersection_areas_add_up(a: SphericalRegion, b: SphericalRegion) -> None:
    lhs = a.area + b.area
    rhs = a.union(b).area + a.intersection(b).area
    assert abs(lhs - rhs) <= _TOL


# Feature: laskin, Property 11
@pytest.mark.req("11.4", "11.5")
@_SETTINGS
@given(a=_regions)
def test_area_and_complement_area_fill_the_sphere(a: SphericalRegion) -> None:
    assert abs(a.area + a.complement().area - 4.0 * math.pi) <= _TOL
