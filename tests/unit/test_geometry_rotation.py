"""Unit tests for ``laskin.geometry.Rotation`` (task 16.1, Requirements 11.1, 11.2)."""
from __future__ import annotations

import numpy as np
import pytest

from laskin.geometry import Rotation

TOL = 1e-12


def _random_rotations(n: int, seed: int = 0) -> list[Rotation]:
    rng = np.random.default_rng(seed)
    return [Rotation(q) for q in rng.normal(size=(n, 4))]


def _angle_between(a: Rotation, b: Rotation) -> float:
    """Rotation angle of ``a`` followed by the inverse of ``b``."""
    return a.then(b.inverse()).angle


class TestConvention:
    @pytest.mark.req("11.1")
    def test_scalar_first(self) -> None:
        r = Rotation([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(r.apply([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0])

    def test_quaternion_is_normalised_with_nonnegative_scalar(self) -> None:
        r = Rotation([-2.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(r.quaternion, [1.0, 0.0, 0.0, 0.0])

    @pytest.mark.req("11.1")
    def test_active_right_handed_quarter_turn_about_z(self) -> None:
        r = Rotation.from_axis_angle([0.0, 0.0, 1.0], np.pi / 2)
        np.testing.assert_allclose(r.apply([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=TOL)

    def test_apply_matches_matrix(self) -> None:
        v = np.array([0.3, -1.2, 2.5])
        for r in _random_rotations(10):
            np.testing.assert_allclose(r.apply(v), r.as_matrix() @ v, atol=1e-13)

    def test_apply_many_vectors(self) -> None:
        r = Rotation.from_axis_angle([0.0, 0.0, 1.0], np.pi / 2)
        out = r.apply(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        np.testing.assert_allclose(out, [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], atol=TOL)

    def test_then_applies_self_first(self) -> None:
        a = Rotation.from_axis_angle([0.0, 0.0, 1.0], np.pi / 2)
        b = Rotation.from_axis_angle([1.0, 0.0, 0.0], np.pi / 2)
        v = np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(a.then(b).apply(v), b.apply(a.apply(v)), atol=TOL)
        np.testing.assert_allclose(a.then(b).apply(v), [0.0, 0.0, 1.0], atol=TOL)

    def test_inverse(self) -> None:
        for r in _random_rotations(5):
            assert r.then(r.inverse()).angle < TOL

    @pytest.mark.req("11.1")
    def test_euler_is_intrinsic_z_y_x(self) -> None:
        yaw, pitch, roll = 0.3, -0.4, 0.5
        r = Rotation.from_euler(yaw, pitch, roll)
        rz = Rotation.from_axis_angle([0, 0, 1], yaw).as_matrix()
        ry = Rotation.from_axis_angle([0, 1, 0], pitch).as_matrix()
        rx = Rotation.from_axis_angle([1, 0, 0], roll).as_matrix()
        np.testing.assert_allclose(r.as_matrix(), rz @ ry @ rx, atol=TOL)


class TestRoundTrips:
    def test_quaternion(self) -> None:
        for r in _random_rotations(200):
            assert _angle_between(Rotation(r.quaternion), r) < TOL

    def test_matrix(self) -> None:
        for r in _random_rotations(200, seed=1):
            assert _angle_between(Rotation.from_matrix(r.as_matrix()), r) < TOL

    def test_axis_angle(self) -> None:
        for r in _random_rotations(200, seed=2):
            axis, angle = r.as_axis_angle()
            assert _angle_between(Rotation.from_axis_angle(axis, angle), r) < TOL

    def test_euler(self) -> None:
        for r in _random_rotations(200, seed=3):
            assert _angle_between(Rotation.from_euler(*r.as_euler()), r) < TOL

    def test_euler_angles_recovered(self) -> None:
        angles = (0.7, 0.2, -1.1)
        np.testing.assert_allclose(Rotation.from_euler(*angles).as_euler(), angles, atol=TOL)

    def test_matrix_from_all_rotation_branches(self) -> None:
        # Half-turns about each axis exercise every branch of the matrix conversion.
        for axis in np.eye(3):
            r = Rotation.from_axis_angle(axis, np.pi)
            assert _angle_between(Rotation.from_matrix(r.as_matrix()), r) < TOL

    def test_small_angle_axis_angle(self) -> None:
        r = Rotation.from_axis_angle([0.0, 1.0, 0.0], 1e-10)
        axis, angle = r.as_axis_angle()
        assert angle == pytest.approx(1e-10, rel=1e-12)
        np.testing.assert_allclose(axis, [0.0, 1.0, 0.0])

    def test_identity_axis_angle(self) -> None:
        axis, angle = Rotation([1.0, 0.0, 0.0, 0.0]).as_axis_angle()
        assert angle == 0.0
        assert np.linalg.norm(axis) == pytest.approx(1.0)

    def test_angle_in_range(self) -> None:
        for r in _random_rotations(50, seed=4):
            assert 0.0 <= r.as_axis_angle()[1] <= np.pi

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_euler_gimbal_lock_still_reproduces_rotation(self, sign: float) -> None:
        r = Rotation.from_euler(0.4, sign * np.pi / 2, 0.9)
        assert _angle_between(Rotation.from_euler(*r.as_euler()), r) < 1e-7


class TestValidation:
    @pytest.mark.parametrize(
        "q", [[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [np.nan, 0.0, 0.0, 1.0]]
    )
    def test_bad_quaternion(self, q: list[float]) -> None:
        with pytest.raises(ValueError, match="quaternion"):
            Rotation(q)

    def test_zero_axis(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            Rotation.from_axis_angle([0.0, 0.0, 0.0], 1.0)

    def test_bad_axis_shape(self) -> None:
        with pytest.raises(ValueError, match="axis"):
            Rotation.from_axis_angle([1.0, 0.0], 1.0)

    def test_matrix_not_a_rotation(self) -> None:
        with pytest.raises(ValueError, match="matrix"):
            Rotation.from_matrix(np.diag([1.0, 1.0, -1.0]))
        with pytest.raises(ValueError, match="matrix"):
            Rotation.from_matrix(np.ones((3, 3)))
        with pytest.raises(ValueError, match="matrix"):
            Rotation.from_matrix(np.eye(2))

    def test_bad_vector_shape(self) -> None:
        with pytest.raises(ValueError, match="vector"):
            Rotation([1.0, 0.0, 0.0, 0.0]).apply([1.0, 2.0])

    def test_non_finite_euler(self) -> None:
        with pytest.raises(ValueError, match="angle"):
            Rotation.from_euler(np.inf, 0.0, 0.0)
