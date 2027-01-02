"""Unit tests for :class:`laskin.diff.Taylor` (task 24.1)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, Hessian, Taylor, variables
from laskin.errors import DimensionError

Array = NDArray[np.float64]

UNARY: dict[str, tuple[Callable[[Any], Any], float]] = {
    "sqrt": (np.sqrt, 1.7),
    "exp": (np.exp, 0.4),
    "log": (np.log, 1.3),
    "sin": (np.sin, 0.6),
    "cos": (np.cos, 0.6),
    "tan": (np.tan, 0.6),
    "arcsin": (np.arcsin, 0.3),
    "arccos": (np.arccos, 0.3),
    "arctan": (np.arctan, 0.8),
    "sinh": (np.sinh, 0.5),
    "cosh": (np.cosh, 0.5),
    "tanh": (np.tanh, 0.5),
    "arcsinh": (np.arcsinh, 0.9),
    "arccosh": (np.arccosh, 2.2),
    "arctanh": (np.arctanh, 0.4),
    "square": (np.square, 1.1),
    "reciprocal": (np.reciprocal, 1.4),
    "absolute": (np.absolute, -0.7),
}


def tay(x: Any) -> Taylor:
    assert isinstance(x, Taylor)
    return x


def seed(x: Any, order: int = 4) -> Taylor:
    return Taylor.variables(np.asarray(x, dtype=float), order)


@pytest.mark.req("2.1")
class TestSeedingAndStorage:
    def test_variables_function_returns_taylor_above_second_order(self) -> None:
        t = variables([1.0, 2.0], order=3)
        assert isinstance(t, Taylor)
        assert t.order == 3
        assert t.n == 2
        assert t.shape == (2,)

    def test_variables_keeps_gradient_and_hessian(self) -> None:
        assert isinstance(variables([1.0], order=1), Gradient)
        assert isinstance(variables([1.0], order=2), Hessian)

    def test_coefficient_count(self) -> None:
        t = seed([1.0, 2.0, 3.0], order=4)
        assert t.coeffs.shape == (3, math.comb(3 + 4, 4))

    def test_seed_values_and_first_derivatives(self) -> None:
        t = seed([1.0, 2.0])
        np.testing.assert_array_equal(t.value, [1.0, 2.0])
        np.testing.assert_array_equal(t.deriv, np.eye(2))

    def test_monomial_coefficients_of_product(self) -> None:
        x, y = seed([2.0, 3.0], order=3)
        p = x * x * y  # (2+a)^2 (3+b)
        assert p.coefficient((2, 1)) == pytest.approx(1.0)
        assert p.coefficient((2, 0)) == pytest.approx(3.0)
        assert p.coefficient((1, 1)) == pytest.approx(4.0)
        assert p.coefficient((0, 1)) == pytest.approx(4.0)
        assert p.derivative((2, 1)) == pytest.approx(2.0)

    def test_exp_multivariate_coefficients_are_exact(self) -> None:
        x = seed([0.3, -0.2], order=4)
        e = tay(np.exp(x[0] + x[1]))
        base = math.exp(0.1)
        for a in range(5):
            for b in range(5 - a):
                want = base / (math.factorial(a) * math.factorial(b))
                assert e.coefficient((a, b)) == pytest.approx(want, rel=1e-13)

    def test_bad_coefficient_shape(self) -> None:
        with pytest.raises(DimensionError):
            Taylor(np.zeros((3, 4)), 2, 2)

    def test_bad_order(self) -> None:
        with pytest.raises(ValueError, match="order"):
            Taylor.variables(np.array([1.0]), 0)

    def test_empty_seed(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            Taylor.variables(np.array([]), 2)

    def test_derivative_bad_multi_index(self) -> None:
        t = seed([1.0, 2.0], order=2)
        with pytest.raises(ValueError, match="multi-index"):
            t.derivative((3, 0))
        with pytest.raises(ValueError, match="multi-index"):
            t.derivative((1,))

    def test_second_needs_order_two(self) -> None:
        with pytest.raises(ValueError, match="order"):
            _ = seed([1.0], order=1).second

    def test_indexing_reshape_transpose_iteration(self) -> None:
        t = seed([[1.0, 2.0], [3.0, 4.0]], order=2)
        assert t.n == 4
        assert t[0, 1].value == 2.0
        assert t.T.value[0, 1] == 3.0
        assert t.reshape(4).shape == (4,)
        assert len(t) == 2
        assert [r.shape for r in t] == [(2,), (2,)]
        assert "Taylor" in repr(t)
        with pytest.raises(TypeError):
            len(t[0, 0])
        with pytest.raises(TypeError):
            iter(t[0, 0])


@pytest.mark.req("2.1")
class TestAgainstGradientAndHessian:
    @pytest.mark.parametrize("name", sorted(UNARY))
    def test_unary_matches_hessian(self, name: str) -> None:
        f, x0 = UNARY[name]
        x0s = np.array([x0, x0 * 0.5 + 0.1])
        t = tay(f(seed(x0s, 4)))
        h = f(variables(x0s, order=2))
        np.testing.assert_allclose(t.value, h.value, rtol=1e-13)
        np.testing.assert_allclose(t.deriv, h.deriv, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(t.second, h.second, rtol=1e-12, atol=1e-14)

    def test_binary_operations_match_hessian(self) -> None:
        x0 = np.array([0.7, 1.3, -0.4])

        def fn(p: Any) -> Any:
            a, b, c = p[0], p[1], p[2]
            return (a * b - c / b) ** 2 + np.arctan2(a, b) * np.exp(c) + a**c.value * b

        t = tay(fn(seed(x0, 3)))
        h = fn(variables(x0, order=2))
        np.testing.assert_allclose(t.value, h.value, rtol=1e-13)
        np.testing.assert_allclose(t.deriv, h.deriv, rtol=1e-12)
        np.testing.assert_allclose(t.second, h.second, rtol=1e-11)

    def test_power_with_variable_exponent(self) -> None:
        x0 = np.array([1.4, 0.8])
        t = tay(seed(x0, 3)[0] ** seed(x0, 3)[1])
        h: Any = variables(x0, order=2)[0] ** variables(x0, order=2)[1]
        np.testing.assert_allclose(t.value, h.value, rtol=1e-13)
        np.testing.assert_allclose(t.deriv, h.deriv, rtol=1e-12)
        np.testing.assert_allclose(t.second, h.second, rtol=1e-11)

    def test_scalar_base_with_variable_exponent(self) -> None:
        x = seed([0.5], 3)
        t = tay(2.0**x)
        np.testing.assert_allclose(t.derivative((3,)), math.log(2.0) ** 3 * 2.0**0.5, rtol=1e-12)

    def test_vector_operations_match_hessian(self) -> None:
        x0 = np.array([0.3, -0.5, 1.2, 0.9, 0.4, -0.8])

        def fn(p: Any) -> Any:
            a, b = p[:3], p[3:]
            return lk.norm(lk.cross(a, b)) + lk.dot(a, b) + lk.norm(a + b)

        t = tay(fn(seed(x0, 3)))
        h = fn(variables(x0, order=2))
        np.testing.assert_allclose(t.value, h.value, rtol=1e-13)
        np.testing.assert_allclose(t.deriv, h.deriv, rtol=1e-12)
        np.testing.assert_allclose(t.second, h.second, rtol=1e-11)

    def test_matmul_shapes_match_hessian(self) -> None:
        rng = np.random.default_rng(5)
        x0 = rng.normal(size=12)
        m = rng.normal(size=(2, 3))

        def fn(p: Any) -> Any:
            a = p[:6].reshape((2, 3))
            b = p[6:].reshape((3, 2))
            return lk.concat([(a @ b).reshape(4), a @ p[6:9], p[6:9] @ b, m @ b[:, 0]])

        t = tay(fn(seed(x0, 2)))
        h = fn(variables(x0, order=2))
        np.testing.assert_allclose(t.value, h.value, rtol=1e-12)
        np.testing.assert_allclose(t.deriv, h.deriv, rtol=1e-12)
        np.testing.assert_allclose(t.second, h.second, rtol=1e-11)

    def test_first_order_matches_gradient(self) -> None:
        x0 = np.array([0.4, 1.1])

        def fn(p: Any) -> Any:
            return np.sin(p[0]) * np.cosh(p[1]) / (1.0 + p[0] * p[1])

        t = tay(fn(seed(x0, 1)))
        g = fn(variables(x0, order=1))
        np.testing.assert_allclose(t.deriv, g.deriv, rtol=1e-13)

    def test_plain_operands_are_constants(self) -> None:
        x = seed([1.5, 2.5], 3)
        y = 2.0 - 3.0 * x + np.array([1.0, 1.0]) / x
        assert isinstance(y, Taylor)
        assert y.deriv[0, 0] == pytest.approx(-3.0 - 1.0 / 1.5**2)
        assert (1.0 + x).value[0] == 2.5
        assert (x - 1.0).value[1] == 1.5
        assert (+x).value[0] == 1.5
        assert (-x).deriv[0, 0] == -1.0

    def test_abs_of_negative(self) -> None:
        x = seed([-2.0], 3)
        a = tay(abs(x))
        assert a.value[0] == 2.0
        assert a.deriv[0, 0] == -1.0


@pytest.mark.req("2.1")
class TestNumericalDifferences:
    def test_high_order_derivatives_by_finite_differences(self) -> None:
        def f(a: Any, b: Any) -> Any:
            return np.sin(a * b) * np.exp(a - 0.5 * b) + np.sqrt(1.0 + a * a)

        a0, b0 = 0.35, 0.6
        t = tay(f(*seed([a0, b0], 5)))
        h = 1e-3

        # d^3 f / da^2 db by central differences on the analytic-in-b first derivative.
        def d_db(a: float) -> float:
            return float((f(a, b0 + h) - f(a, b0 - h)) / (2 * h))

        d2 = (d_db(a0 + h) - 2 * d_db(a0) + d_db(a0 - h)) / h**2
        assert t.derivative((2, 1)) == pytest.approx(d2, rel=1e-4)

    def test_taylor_polynomial_reproduces_function(self) -> None:
        x0 = np.array([0.4, -0.3])
        t = tay(np.exp(np.sin(seed(x0, 6)[0]) * np.cos(seed(x0, 6)[1])))
        step = np.array([0.05, -0.04])
        total = 0.0
        for a in range(7):
            for b in range(7 - a):
                total += float(t.coefficient((a, b))) * step[0] ** a * step[1] ** b
        truth = math.exp(math.sin(0.45) * math.cos(-0.34))
        assert total == pytest.approx(truth, rel=1e-10)


@pytest.mark.req("2.2")
class TestNumpyIntegration:
    def test_ufuncs_dispatch(self) -> None:
        x = seed([0.5], 3)
        for f in (np.sin, np.cos, np.exp, np.sqrt, np.arctan):
            assert isinstance(f(x), Taylor)
        assert isinstance(np.arctan2(x, x + 1.0), Taylor)
        assert isinstance(np.matmul(seed([1.0, 2.0], 2), np.eye(2)), Taylor)
        assert isinstance(np.add(1.0, x), Taylor)

    def test_laskin_ops_accept_taylor(self) -> None:
        x = seed([0.5, 0.7, 0.9], 3)
        assert isinstance(lk.sin(x), Taylor)
        assert isinstance(lk.norm(x), Taylor)
        assert isinstance(lk.dot(x, x), Taylor)
        assert isinstance(lk.cross(x, x), Taylor)
        assert isinstance(lk.concat([x, x]), Taylor)
        assert lk.concat([x, np.zeros(2)]).shape == (5,)
        assert isinstance(lk.atan2(x[0], x[1]), Taylor)

    def test_concat_mixed_derivative_types_rejected(self) -> None:
        with pytest.raises(TypeError):
            lk.concat([seed([1.0], 2), variables([1.0], order=1)])

    def test_unsupported_ufunc_and_kwargs(self) -> None:
        x = seed([0.5], 2)
        with pytest.raises(TypeError):
            np.add.reduce(x)
        with pytest.raises(TypeError):
            np.floor(x)
        with pytest.raises(TypeError):
            np.add(x, x, out=np.zeros(1))

    @pytest.mark.parametrize("func", [np.concatenate, np.linalg.norm, np.sum, np.stack])
    def test_non_ufunc_functions_raise_type_error(self, func: Callable[..., Any]) -> None:
        x = seed([0.5, 0.6], 2)
        with pytest.raises(TypeError, match="not supported for Taylor"):
            func([x, x]) if func in (np.concatenate, np.stack) else func(x)

    def test_array_conversion_refused(self) -> None:
        with pytest.raises(TypeError):
            np.asarray(seed([1.0], 2))

    def test_mixing_with_other_derivative_types_rejected(self) -> None:
        t = seed([1.0], 2)
        with pytest.raises(TypeError):
            _ = t + variables([1.0], order=1)
        with pytest.raises(TypeError):
            _ = variables([1.0], order=2) * t


@pytest.mark.req("2.3")
class TestComparisons:
    def test_compare_values_only(self) -> None:
        a = seed([1.0, 2.0], 3)
        b = Taylor.variables(np.array([1.0, 3.0]), 3) * 2.0
        np.testing.assert_array_equal(a < b, [True, True])
        np.testing.assert_array_equal(a <= 1.0, [True, False])
        np.testing.assert_array_equal(a > 1.0, [False, True])
        np.testing.assert_array_equal(a >= 1.0, [True, True])
        np.testing.assert_array_equal(a == 1.0, [True, False])
        np.testing.assert_array_equal(a != 1.0, [False, True])
        np.testing.assert_array_equal(np.isfinite(a), [True, True])

    def test_not_hashable(self) -> None:
        with pytest.raises(TypeError):
            hash(seed([1.0], 2))


@pytest.mark.req("2.4")
class TestUndefinedDerivatives:
    def test_sqrt_at_zero(self) -> None:
        r = tay(np.sqrt(seed([0.0], 3)))
        assert r.value[0] == 0.0
        assert not np.isfinite(r.coeffs[0, 1:]).all()

    def test_log_at_zero(self) -> None:
        with np.errstate(all="ignore"):
            r = tay(np.log(seed([0.0], 3)))
        assert r.value[0] == -np.inf
        assert not np.isfinite(r.deriv).any()

    def test_abs_at_zero(self) -> None:
        r = tay(np.absolute(seed([0.0, 1.0], 3)))
        assert r.value[0] == 0.0
        assert np.isnan(r.deriv[0, 0])
        assert r.deriv[1, 1] == 1.0

    def test_arcsin_at_one(self) -> None:
        with np.errstate(all="ignore"):
            r = tay(np.arcsin(seed([1.0], 3)))
        assert r.value[0] == pytest.approx(math.pi / 2)
        assert not np.isfinite(r.deriv).any()

    def test_division_by_zero_keeps_value_semantics(self) -> None:
        with np.errstate(all="ignore"):
            r = tay(seed([1.0, 0.0], 2)[0] / seed([1.0, 0.0], 2)[1])
        assert r.value == np.inf
        assert not np.isfinite(r.deriv).all()

    def test_polynomial_power_at_zero_is_exact(self) -> None:
        r = tay(seed([0.0], 4) ** 3)
        np.testing.assert_allclose(r.coeffs[0], [0, 0, 0, 1, 0])


@pytest.mark.req("2.5")
class TestDimensionErrors:
    def test_different_parameter_counts(self) -> None:
        a, b = seed([1.0, 2.0], 3), seed([1.0, 2.0, 3.0], 3)
        with pytest.raises(DimensionError):
            _ = a[0] + b[0]
        with pytest.raises(DimensionError):
            np.arctan2(a[0], b[0])
        with pytest.raises(DimensionError):
            lk.concat([a, b])

    def test_different_orders(self) -> None:
        a, b = seed([1.0, 2.0], 3), seed([1.0, 2.0], 4)
        with pytest.raises(DimensionError):
            _ = a * b

    def test_matmul_count_mismatch(self) -> None:
        with pytest.raises(DimensionError):
            _ = seed([1.0, 2.0], 2) @ seed([1.0, 2.0, 3.0], 2)[:2]

    def test_matmul_inner_shape_mismatch(self) -> None:
        with pytest.raises(ValueError):
            _ = seed([1.0, 2.0], 2) @ np.ones(3)
        with pytest.raises(ValueError, match="1-D"):
            _ = seed([1.0, 2.0], 2)[0] @ np.ones(3)
