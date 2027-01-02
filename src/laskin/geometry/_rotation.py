"""Rotations in three dimensions.

The one convention used everywhere in :mod:`laskin.geometry`:

- A rotation is *active*: it turns vectors within a fixed frame. It does not change
  the frame. The frame is right-handed.
- The quaternion is scalar-first, ``q = (w, x, y, z)``, with unit norm.
  ``w = cos(angle / 2)`` and ``(x, y, z) = sin(angle / 2) * axis``.
  A vector ``v`` maps to ``q v q*``. Since ``q`` and ``-q`` are the same rotation,
  the stored quaternion always has ``w >= 0``.
- The matrix ``R`` satisfies ``v' = R @ v``.
- The axis-angle form is a unit axis and an angle in ``[0, pi]``, positive by the
  right-hand rule about the axis.
- The Euler angles are ``(yaw, pitch, roll)``: an intrinsic Z-Y'-X'' sequence, so
  ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``. Yaw and roll lie in ``[-pi, pi]``, pitch in
  ``[-pi/2, pi/2]``. At ``pitch = +-pi/2`` yaw and roll are not separable (gimbal
  lock); roll is then reported as zero and yaw carries the whole rotation.
- All angles are in radians. All quantities are dimensionless or SI.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Rotation"]

_Array = NDArray[np.float64]

# Below this cosine of pitch, yaw and roll cannot be told apart in floating point.
_GIMBAL_EPS = 1e-12
# How far a matrix may be from orthonormal and still count as a rotation.
_MATRIX_TOL = 1e-8


def _as_float_array(value: ArrayLike, name: str, shape: tuple[int, ...]) -> _Array:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, received {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


class Rotation:
    """A rotation of vectors within a fixed frame, stored as a unit quaternion.

    See the module docstring for the convention shared by every conversion.

    Args:
        quaternion: Scalar-first quaternion ``(w, x, y, z)``. It is normalised, and
            negated if needed so that ``w >= 0``.

    Returns:
        A new :class:`Rotation`.

    Raises:
        ValueError: If ``quaternion`` does not have shape ``(4,)``, is not finite, or
            has zero norm.

    Example:
        >>> import numpy as np
        >>> r = Rotation.from_axis_angle([0, 0, 1], np.pi / 2)
        >>> np.round(r.apply([1.0, 0.0, 0.0]), 12).tolist()
        [0.0, 1.0, 0.0]

    Reference:
        Shuster, M. D. (1993). A survey of attitude representations. Journal of the
        Astronautical Sciences, 41(4), 439-517.
    """

    __slots__ = ("_q",)

    def __init__(self, quaternion: ArrayLike) -> None:
        q = _as_float_array(quaternion, "quaternion", (4,))
        norm = float(np.linalg.norm(q))
        if norm == 0.0 or not np.isfinite(norm):
            raise ValueError("quaternion must have non-zero finite norm")
        q = q / norm
        if q[0] < 0.0:
            q = -q
        q.setflags(write=False)
        self._q: _Array = q

    def __repr__(self) -> str:
        w, x, y, z = (float(c) for c in self._q)
        return f"Rotation(quaternion=({w!r}, {x!r}, {y!r}, {z!r}))"

    # Constructors

    @classmethod
    def identity(cls) -> Rotation:
        """Return the rotation that leaves every vector unchanged."""
        return cls([1.0, 0.0, 0.0, 0.0])

    @classmethod
    def from_axis_angle(cls, axis: ArrayLike, angle: float) -> Rotation:
        """Build a rotation of ``angle`` radians about ``axis`` (right-hand rule).

        Args:
            axis: Rotation axis, shape ``(3,)``. It need not have unit length.
            angle: Rotation angle in radians. Any finite value is accepted.

        Returns:
            The rotation.

        Raises:
            ValueError: If ``axis`` is not a finite, non-zero 3-vector or ``angle`` is
                not finite.

        Example:
            >>> Rotation.from_axis_angle([0, 0, 2], 0.0).as_axis_angle()[1]
            0.0

        Reference:
            Shuster (1993), section on the Euler axis and angle.
        """
        a = _as_float_array(axis, "axis", (3,))
        norm = float(np.linalg.norm(a))
        if norm == 0.0:
            raise ValueError("axis must be non-zero")
        theta = float(angle)
        if not np.isfinite(theta):
            raise ValueError("angle must be finite")
        half = 0.5 * theta
        return cls(np.concatenate(([np.cos(half)], np.sin(half) * a / norm)))

    @classmethod
    def from_matrix(cls, matrix: ArrayLike) -> Rotation:
        """Build a rotation from a proper orthogonal 3x3 matrix.

        Args:
            matrix: Rotation matrix ``R`` with ``v' = R @ v``. It must be orthonormal
                with determinant +1, each within 1e-8.

        Returns:
            The rotation.

        Raises:
            ValueError: If ``matrix`` is not a 3x3 rotation matrix.

        Example:
            >>> import numpy as np
            >>> Rotation.from_matrix(np.eye(3)).as_axis_angle()[1]
            0.0

        Reference:
            Shepperd, S. W. (1978). Quaternion from rotation matrix. Journal of
            Guidance and Control, 1(3), 223-224.
        """
        m = _as_float_array(matrix, "matrix", (3, 3))
        if (
            np.max(np.abs(m @ m.T - np.eye(3))) > _MATRIX_TOL
            or abs(float(np.linalg.det(m)) - 1.0) > _MATRIX_TOL
        ):
            raise ValueError("matrix must be a proper rotation matrix (orthonormal, det +1)")
        # Shepperd's method: divide by the largest of the four quaternion components.
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        diag = (m[0, 0], m[1, 1], m[2, 2])
        k = int(np.argmax(diag))
        if tr >= diag[k]:
            s = 2.0 * np.sqrt(1.0 + tr)
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                 (m[1, 0] - m[0, 1]) / s]
        elif k == 0:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s,
                 (m[0, 2] + m[2, 0]) / s]
        elif k == 1:
            s = 2.0 * np.sqrt(1.0 - m[0, 0] + m[1, 1] - m[2, 2])
            q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s,
                 (m[1, 2] + m[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 - m[0, 0] - m[1, 1] + m[2, 2])
            q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
                 0.25 * s]
        return cls(q)

    @classmethod
    def from_euler(cls, yaw: float, pitch: float, roll: float) -> Rotation:
        """Build ``Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (intrinsic Z-Y'-X'').

        Args:
            yaw: Angle about Z in radians.
            pitch: Angle about Y in radians.
            roll: Angle about X in radians.

        Returns:
            The rotation.

        Raises:
            ValueError: If any angle is not finite.

        Example:
            >>> yaw, pitch, roll = Rotation.from_euler(0.5, 0.2, -0.1).as_euler()
            >>> round(yaw, 12), round(pitch, 12), round(roll, 12)
            (0.5, 0.2, -0.1)

        Reference:
            Shuster (1993), section on Euler angles.
        """
        angles = _as_float_array([yaw, pitch, roll], "angle", (3,))
        cy, cp, cr = np.cos(0.5 * angles)
        sy, sp, sr = np.sin(0.5 * angles)
        return cls(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ]
        )

    # Conversions

    @property
    def quaternion(self) -> _Array:
        """The unit quaternion ``(w, x, y, z)`` with ``w >= 0``, as a read-only array."""
        return self._q

    @property
    def angle(self) -> float:
        """The rotation angle in ``[0, pi]``, in radians."""
        return float(2.0 * np.arctan2(np.linalg.norm(self._q[1:]), self._q[0]))

    def as_matrix(self) -> _Array:
        """Return the 3x3 rotation matrix ``R`` with ``v' = R @ v``."""
        w, x, y, z = (float(c) for c in self._q)
        return np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ]
        )

    def as_axis_angle(self) -> tuple[_Array, float]:
        """Return ``(axis, angle)`` with a unit axis and ``angle`` in ``[0, pi]``.

        For the identity rotation the angle is 0 and the axis is ``(1, 0, 0)``.
        """
        vec = self._q[1:]
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return np.array([1.0, 0.0, 0.0]), 0.0
        return vec / norm, float(2.0 * np.arctan2(norm, self._q[0]))

    def as_euler(self) -> tuple[float, float, float]:
        """Return ``(yaw, pitch, roll)`` for ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.

        Pitch lies in ``[-pi/2, pi/2]``. At ``pitch = +-pi/2`` roll is reported as 0.
        """
        w, x, y, z = (float(c) for c in self._q)
        r00 = 1.0 - 2.0 * (y * y + z * z)
        r10 = 2.0 * (w * z + x * y)
        r20 = 2.0 * (x * z - w * y)
        r21 = 2.0 * (y * z + w * x)
        r22 = 1.0 - 2.0 * (x * x + y * y)
        cos_pitch = float(np.hypot(r00, r10))
        pitch = float(np.arctan2(-r20, cos_pitch))
        if cos_pitch < _GIMBAL_EPS:
            r01 = 2.0 * (x * y - w * z)
            r11 = 1.0 - 2.0 * (x * x + z * z)
            return float(np.arctan2(-r01, r11)), pitch, 0.0
        return float(np.arctan2(r10, r00)), pitch, float(np.arctan2(r21, r22))

    # Operations

    def apply(self, v: ArrayLike) -> _Array:
        """Rotate a vector, or an array of vectors, about the origin.

        Args:
            v: Vector of shape ``(3,)``, or array of shape ``(..., 3)``.

        Returns:
            The rotated vectors, same shape as ``v``.

        Raises:
            ValueError: If the last axis of ``v`` does not have length 3 or ``v`` is
                not finite.

        Example:
            >>> Rotation.identity().apply([1.0, 2.0, 3.0]).tolist()
            [1.0, 2.0, 3.0]

        Reference:
            Shuster (1993), section on the quaternion rotation operator.
        """
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim == 0 or arr.shape[-1] != 3:
            raise ValueError(f"vector must have last axis of length 3, received {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("vector must be finite")
        w = self._q[0]
        u = self._q[1:]
        t = 2.0 * np.cross(u, arr)
        out: _Array = arr + w * t + np.cross(u, t)
        return out

    def then(self, other: Rotation) -> Rotation:
        """Return the rotation that applies ``self`` first, then ``other``.

        Args:
            other: The rotation applied second.

        Returns:
            The composed rotation: ``result.apply(v) == other.apply(self.apply(v))``.

        Raises:
            TypeError: If ``other`` is not a :class:`Rotation`.

        Example:
            >>> r = Rotation.from_axis_angle([0, 0, 1], 0.5)
            >>> round(r.then(r.inverse()).angle, 12)
            0.0

        Reference:
            Shuster (1993), section on quaternion composition.
        """
        if not isinstance(other, Rotation):
            raise TypeError("other must be a Rotation")
        w1, x1, y1, z1 = (float(c) for c in other._q)
        w2, x2, y2, z2 = (float(c) for c in self._q)
        return Rotation(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )

    def inverse(self) -> Rotation:
        """Return the rotation that undoes this one."""
        q: Any = self._q * np.array([1.0, -1.0, -1.0, -1.0])
        return Rotation(q)
