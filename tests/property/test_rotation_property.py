"""Property 10: rotations survive conversion.

**Property 10: Rotations survive conversion.**
**Validates: Requirements 11.2**

Converting a rotation to a quaternion, matrix, axis-angle or Euler form and back gives the
same rotation within 1e-12 rad, excluding Euler singularities.

Generators and tolerances
-------------------------
Rotations come from four independent standard-normal components normalised to a unit
quaternion, so they are uniform over all rotations, including angles near 0 and pi. The
Euler round trip is checked only when ``|pitch| <= pi/2 - 1e-3``: closer to gimbal lock the
Euler angles are ill-conditioned and the rotation is not defined by them alone.

The distance between two rotations is the angle of ``conj(a) * b``, computed as
``2 * atan2(|vec|, |w|)`` from the quaternion product. Unlike ``arccos`` of a dot product it
stays accurate near zero, and ``|w|`` makes it blind to the sign of the quaternion. The
tolerance is the required 1e-12 rad.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from laskin.geometry import Rotation

Array = NDArray[np.float64]

_SETTINGS = settings(max_examples=200, deadline=None)
_TOL = 1e-12
_EULER_MARGIN = 1e-3

_quaternions = st.tuples(
    *[st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)] * 4
).filter(lambda q: float(np.linalg.norm(q)) > 1e-3)


def _rotation_distance(a: Rotation, b: Rotation) -> float:
    """Angle in radians of the rotation that takes ``a`` to ``b``."""
    w1, x1, y1, z1 = (float(c) for c in a.quaternion)
    w2, x2, y2, z2 = (float(c) for c in b.quaternion)
    # Product conj(a) * b.
    w = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
    x = w1 * x2 - x1 * w2 - y1 * z2 + z1 * y2
    y = w1 * y2 + x1 * z2 - y1 * w2 - z1 * x2
    z = w1 * z2 - x1 * y2 + y1 * x2 - z1 * w2
    return float(2.0 * np.arctan2(np.sqrt(x * x + y * y + z * z), abs(w)))


def _via_quaternion(r: Rotation) -> Rotation:
    return Rotation(r.quaternion)


def _via_matrix(r: Rotation) -> Rotation:
    return Rotation.from_matrix(r.as_matrix())


def _via_axis_angle(r: Rotation) -> Rotation:
    axis, angle = r.as_axis_angle()
    return Rotation.from_axis_angle(axis, angle)


def _via_euler(r: Rotation) -> Rotation:
    yaw, pitch, roll = r.as_euler()
    return Rotation.from_euler(yaw, pitch, roll)


_FORMS: dict[str, Callable[[Rotation], Rotation]] = {
    "quaternion": _via_quaternion,
    "matrix": _via_matrix,
    "axis_angle": _via_axis_angle,
}


# Feature: laskin, Property 10
@pytest.mark.req("11.2")
@_SETTINGS
@given(q=_quaternions, form=st.sampled_from(sorted(_FORMS)))
def test_rotation_survives_quaternion_matrix_axis_angle(q: tuple[float, ...], form: str) -> None:
    rotation = Rotation(q)
    assert _rotation_distance(rotation, _FORMS[form](rotation)) <= _TOL


# Feature: laskin, Property 10
@pytest.mark.req("11.2")
@_SETTINGS
@given(q=_quaternions)
def test_rotation_survives_euler_away_from_singularities(q: tuple[float, ...]) -> None:
    rotation = Rotation(q)
    _, pitch, _ = rotation.as_euler()
    assume(abs(pitch) <= np.pi / 2 - _EULER_MARGIN)
    assert _rotation_distance(rotation, _via_euler(rotation)) <= _TOL
