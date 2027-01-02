"""Unit tests for ``variables``, ``gradient``, ``jacobian`` and ``hessian`` (task 2.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import laskin as lk
from laskin.diff import Gradient, Hessian, gradient, hessian, jacobian, variables
from laskin.errors import DimensionError


class TestVariables:
    def test_first_order_identity_seed(self) -> None:
        g = variables([1.0, 2.0, 3.0])
        assert isinstance(g, Gradient)
        np.testing.assert_array_equal(g.value, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(g.deriv, np.eye(3))

    def test_second_order_seed(self) -> None:
        h = variables([1.0, 2.0], order=2)
        assert isinstance(h, Hessian)
        np.testing.assert_array_equal(h.deriv, np.eye(2))
        np.testing.assert_array_equal(h.second, np.zeros((2, 2, 2)))

    def test_scalar_gives_one_parameter(self) -> None:
        g = variables(4.0)
        assert isinstance(g, Gradient)
        assert g.shape == () and g.n == 1
        np.testing.assert_array_equal(g.deriv, [1.0])

    def test_matrix_uses_flattened_row_major_order(self) -> None:
        g = variables([[1.0, 2.0], [3.0, 4.0]])
        assert isinstance(g, Gradient)
        assert g.shape == (2, 2) and g.n == 4
        np.testing.assert_array_equal(g.deriv.reshape(4, 4), np.eye(4))
        np.testing.assert_array_equal(g.deriv[1, 0], [0.0, 0.0, 1.0, 0.0])

    @pytest.mark.parametrize("order", [0, -1])
    def test_bad_order(self, order: int) -> None:
        with pytest.raises(ValueError, match="order"):
            variables([1.0], order=order)

    def test_bad_order_type(self) -> None:
        with pytest.raises(ValueError, match="order"):
            variables([1.0], order=1.5)  # type: ignore[call-overload]

    def test_empty_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            variables([])


class TestGradient:
    def test_matches_analytic(self) -> None:
        x = np.array([0.5, 1.5, -2.0])
        g = gradient(lambda v: lk.sin(v[0]) * v[1] ** 2 + v[2], x)
        np.testing.assert_allclose(g, [np.cos(0.5) * 1.5**2, 2 * 1.5 * np.sin(0.5), 1.0])

    def test_scalar_input(self) -> None:
        np.testing.assert_allclose(gradient(lambda v: v**3, 2.0), [12.0])

    def test_constant_is_zeros(self) -> None:
        g = gradient(lambda v: 5.0, [1.0, 2.0])
        np.testing.assert_array_equal(g, [0.0, 0.0])

    def test_non_scalar_output_raises(self) -> None:
        with pytest.raises(DimensionError):
            gradient(lambda v: v * 2.0, [1.0, 2.0])

    def test_plain_non_scalar_output_raises(self) -> None:
        with pytest.raises(DimensionError):
            gradient(lambda v: np.ones(3), [1.0, 2.0])


class TestJacobian:
    def test_matches_analytic(self) -> None:
        def f(v: Any) -> Any:
            return lk.concat([v[0:1] * v[1:2], lk.sin(v[1:2]), v[0:1] ** 2])

        x = np.array([2.0, 0.5])
        expected = np.array([[0.5, 2.0], [0.0, np.cos(0.5)], [4.0, 0.0]])
        np.testing.assert_allclose(jacobian(f, x), expected)

    def test_constant_is_zeros_of_right_shape(self) -> None:
        j = jacobian(lambda v: np.array([1.0, 2.0, 3.0]), [1.0, 2.0])
        assert j.shape == (3, 2)
        assert not j.any()

    def test_scalar_output_raises(self) -> None:
        with pytest.raises(DimensionError):
            jacobian(lambda v: v[0] * 2.0, [1.0, 2.0])

    def test_matrix_output_raises(self) -> None:
        with pytest.raises(DimensionError):
            jacobian(lambda v: v.reshape(1, 2), [1.0, 2.0])


class TestHessian:
    def test_matches_analytic(self) -> None:
        x = np.array([1.0, 2.0])
        h = hessian(lambda v: v[0] ** 2 * v[1] + lk.exp(v[1]), x)
        expected = np.array([[2 * 2.0, 2 * 1.0], [2 * 1.0, np.exp(2.0)]])
        np.testing.assert_allclose(h, expected)
        assert h.shape == (2, 2)

    def test_constant_is_zeros(self) -> None:
        h = hessian(lambda v: 3.0, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(h, np.zeros((3, 3)))

    def test_linear_is_zeros(self) -> None:
        h = hessian(lambda v: 2.0 * v[0] + v[1], [1.0, 2.0])
        np.testing.assert_array_equal(h, np.zeros((2, 2)))

    def test_non_scalar_output_raises(self) -> None:
        with pytest.raises(DimensionError):
            hessian(lambda v: v * 2.0, [1.0, 2.0])
