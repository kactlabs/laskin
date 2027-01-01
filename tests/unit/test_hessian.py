"""Unit tests for :class:`laskin.diff.Hessian` (task 2.3)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, Hessian
from laskin.diff._rules import RULES
from laskin.errors import DimensionError

RNG = np.random.default_rng(2024)
N = 3

Array = NDArray[np.float64]


def hess(x: Any) -> Hessian:
    """Assert ``x`` is a Hessian (NumPy stubs type ufunc results as ndarray)."""
    assert isinstance(x, Hessian)
    return x


def grad(x: Any) -> Gradient:
    assert isinstance(x, Gradient)
    return x


def sym(a: Array) -> Array:
    return np.asarray(0.5 * (a + np.swapaxes(a, -1, -2)))


class Param:
    """A quantity ``x(θ) = x0 + D θ + ½ θᵀ Q θ`` of ``n`` parameters, and its Hessian at 0."""

    def __init__(self, value: Any, n: int = N) -> None:
        self.x0 = np.asarray(value, dtype=float)
        self.d = RNG.normal(size=(*self.x0.shape, n)) * 0.5
        self.q = sym(RNG.normal(size=(*self.x0.shape, n, n))) * 0.5
        self.n = n

    def at(self, theta: Array) -> Array:
        quad = np.einsum("...kl,k,l->...", self.q, theta, theta)
        return np.asarray(self.x0 + self.d @ theta + 0.5 * quad)

    def hessian(self) -> Hessian:
        return Hessian(self.x0, self.d, self.q)


def fd_hessian(f: Callable[[Array], Any], n: int, h: float = 1e-4) -> tuple[Array, Array, Array]:
    """Value, Jacobian and Hessian of ``f(θ)`` at ``θ = 0`` by central differences."""
    e = np.eye(n) * h
    f0 = np.asarray(f(np.zeros(n)), dtype=float)
    jac = np.stack([(f(e[k]) - f(-e[k])) / (2 * h) for k in range(n)], axis=-1)
    hes = np.zeros((*f0.shape, n, n))
    for k in range(n):
        for lq in range(n):
            hes[..., k, lq] = (
                f(e[k] + e[lq]) - f(e[k] - e[lq]) - f(-e[k] + e[lq]) + f(-e[k] - e[lq])
            ) / (4 * h * h)
    return f0, jac, hes


def check(out: Hessian, f: Callable[[Array], Any], n: int = N) -> None:
    f0, jac, hes = fd_hessian(f, n)
    np.testing.assert_allclose(out.value, f0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out.deriv, jac, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(out.second, hes, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(out.second, np.swapaxes(out.second, -1, -2), rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------ storage
@pytest.mark.req("2.1")
def test_storage_shapes() -> None:
    h = Hessian(np.zeros((2, 3)), np.zeros((2, 3, 4)), np.zeros((2, 3, 4, 4)))
    assert h.shape == (2, 3)
    assert h.ndim == 2
    assert h.size == 6
    assert h.n == 4
    assert h.jacobian is h.deriv


def test_scalar_storage() -> None:
    h = Hessian(2.0, [1.0, 0.0], np.zeros((2, 2)))
    assert h.shape == ()
    assert h.deriv.shape == (2,)
    assert h.second.shape == (2, 2)


@pytest.mark.req("17.7")
def test_bad_shapes_raise_dimension_error() -> None:
    with pytest.raises(DimensionError):
        Hessian(np.zeros(3), np.zeros((2, 4)), np.zeros((3, 4, 4)))
    with pytest.raises(DimensionError):
        Hessian(np.zeros(3), 1.0, np.zeros((3, 1, 1)))
    with pytest.raises(DimensionError):
        Hessian(np.zeros(3), np.zeros((3, 4)), np.zeros((3, 4, 3)))
    with pytest.raises(DimensionError):
        Hessian(np.zeros(3), np.zeros((3, 4)), np.zeros((3, 4)))


def test_int_input_is_converted_to_float() -> None:
    h = Hessian(2, [1], [[0]])
    assert h.value.dtype == np.float64
    assert h.second.dtype == np.float64


def test_repr_len_iter() -> None:
    p = Param(np.arange(4.0))
    h = p.hessian()
    assert repr(h).startswith("Hessian(")
    assert len(h) == 4
    items = list(h)
    np.testing.assert_array_equal(items[2].second, h.second[2])
    with pytest.raises(TypeError):
        len(Param(1.0).hessian())
    with pytest.raises(TypeError):
        iter(Param(1.0).hessian())


def test_transpose_and_reshape() -> None:
    h = Param(np.arange(6.0).reshape(2, 3)).hessian()
    t = h.T
    assert t.shape == (3, 2)
    np.testing.assert_array_equal(t.deriv[1, 0], h.deriv[0, 1])
    np.testing.assert_array_equal(t.second[1, 0], h.second[0, 1])
    r = h.reshape(3, 2)
    assert r.shape == (3, 2)
    assert r.second.shape == (3, 2, N, N)
    assert h.reshape((6,)).shape == (6,)


# ----------------------------------------------------------------- indexing
def test_indexing_variants() -> None:
    h = Param(np.arange(12.0).reshape(3, 4)).hessian()
    np.testing.assert_array_equal(h[1].second, h.second[1])
    elem = h[2, 3]
    assert elem.shape == ()
    np.testing.assert_array_equal(elem.second, h.second[2, 3])
    col = h[..., 1]
    np.testing.assert_array_equal(col.second, h.second[:, 1])
    np.testing.assert_array_equal(col.deriv, h.deriv[:, 1])
    assert h[:, 1:3].second.shape == (3, 2, N, N)
    mask = h.value > 5
    np.testing.assert_array_equal(h[mask].second, h.second[mask])
    np.testing.assert_array_equal(h[[0, 2]].second, h.second[[0, 2]])
    assert h[None].shape == (1, 3, 4)
    with pytest.raises(IndexError):
        h[5]


# ------------------------------------------------- derivative accuracy (unary)
UNARY: list[tuple[str, Callable[[Any], Any], float, float]] = [
    ("negative", np.negative, -2.0, 2.0),
    ("positive", np.positive, -2.0, 2.0),
    ("square", np.square, -2.0, 2.0),
    ("reciprocal", np.reciprocal, 0.8, 3.0),
    ("sqrt", np.sqrt, 0.5, 4.0),
    ("exp", np.exp, -2.0, 2.0),
    ("log", np.log, 0.5, 4.0),
    ("sin", np.sin, -3.0, 3.0),
    ("cos", np.cos, -3.0, 3.0),
    ("tan", np.tan, -1.0, 1.0),
    ("arcsin", np.arcsin, -0.8, 0.8),
    ("arccos", np.arccos, -0.8, 0.8),
    ("arctan", np.arctan, -3.0, 3.0),
    ("sinh", np.sinh, -2.0, 2.0),
    ("cosh", np.cosh, -2.0, 2.0),
    ("tanh", np.tanh, -2.0, 2.0),
    ("arcsinh", np.arcsinh, -3.0, 3.0),
    ("arccosh", np.arccosh, 1.5, 4.0),
    ("arctanh", np.arctanh, -0.8, 0.8),
    ("absolute", np.absolute, 0.5, 3.0),
    ("absolute_neg", np.absolute, -3.0, -0.5),
]


@pytest.mark.req("2.1")
@pytest.mark.parametrize(("name", "f", "lo", "hi"), UNARY, ids=[u[0] for u in UNARY])
def test_unary_rules_match_finite_differences(
    name: str, f: Callable[[Any], Any], lo: float, hi: float
) -> None:
    p = Param(np.linspace(lo, hi, 5))
    check(hess(f(p.hessian())), lambda th: f(p.at(th)))


BINARY: list[tuple[str, Callable[[Any, Any], Any]]] = [
    ("add", lambda a, b: a + b),
    ("sub", lambda a, b: a - b),
    ("mul", lambda a, b: a * b),
    ("div", lambda a, b: a / b),
    ("pow", lambda a, b: a**b),
    ("arctan2", np.arctan2),
]


@pytest.mark.req("2.1")
@pytest.mark.parametrize(("name", "f"), BINARY, ids=[b[0] for b in BINARY])
def test_binary_rules_match_finite_differences(name: str, f: Callable[[Any, Any], Any]) -> None:
    a = Param(np.linspace(0.8, 2.5, 5))
    b = Param(np.linspace(1.5, 0.9, 5))
    check(hess(f(a.hessian(), b.hessian())), lambda th: f(a.at(th), b.at(th)))
    # a plain operand is a constant, on either side
    check(hess(f(a.hessian(), b.x0)), lambda th: f(a.at(th), b.x0))
    check(hess(f(a.x0, b.hessian())), lambda th: f(a.x0, b.at(th)))


@pytest.mark.req("2.1")
def test_analytic_examples() -> None:
    x = Hessian(2.0, [1.0, 0.0], np.zeros((2, 2)))
    y = Hessian(3.0, [0.0, 1.0], np.zeros((2, 2)))
    f = hess(x * x * y)  # x^2 y: fxx = 2y, fxy = 2x, fyy = 0
    np.testing.assert_allclose(f.deriv, [12.0, 4.0])
    np.testing.assert_allclose(f.second, [[6.0, 4.0], [4.0, 0.0]])
    s = hess(np.sin(x))
    np.testing.assert_allclose(s.second, [[-np.sin(2.0), 0.0], [0.0, 0.0]])
    e = hess(np.exp(x * y))
    np.testing.assert_allclose(
        e.second, np.exp(6.0) * np.array([[9.0, 1.0 + 6.0], [7.0, 4.0]]), rtol=1e-14
    )


def test_power_special_cases() -> None:
    x = Hessian(np.array([0.0, 2.0]), np.ones((2, 1)), np.zeros((2, 1, 1)))
    np.testing.assert_array_equal(hess(x**0).second[:, 0, 0], [0.0, 0.0])
    np.testing.assert_array_equal(hess(x**1).second[:, 0, 0], [0.0, 0.0])
    np.testing.assert_array_equal(hess(x**2).second[:, 0, 0], [2.0, 2.0])
    np.testing.assert_allclose(hess(x**3).second[:, 0, 0], [0.0, 12.0])
    e = Hessian(3.0, [1.0], [[0.0]])
    np.testing.assert_allclose(hess(2.0**e).second, [[8.0 * np.log(2.0) ** 2]], rtol=1e-14)


def test_first_order_agrees_with_gradient() -> None:
    p = Param(np.linspace(0.6, 2.0, 5))
    g = Gradient(p.x0, p.d)
    for f in (np.exp, np.log, np.sqrt, np.tanh, lambda z: z * z / (1.0 + z)):
        h, gr = hess(f(p.hessian())), grad(f(g))
        np.testing.assert_array_equal(h.value, gr.value)
        np.testing.assert_allclose(h.deriv, gr.deriv, rtol=1e-14)


@pytest.mark.req("2.4")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_undefined_derivatives_are_non_finite_with_correct_value() -> None:
    h = Hessian(np.array([0.0]), np.ones((1, 1)), np.zeros((1, 1, 1)))
    s = hess(np.sqrt(h))
    assert s.value[0] == 0.0
    assert not np.isfinite(s.second).any()
    assert not np.isfinite(hess(np.log(h)).second).any()
    a = hess(abs(h))
    assert a.value[0] == 0.0
    assert not np.isfinite(a.second).any()
    assert not np.isfinite(hess(1.0 / h).second).any()


def test_no_warnings_from_singular_derivatives(recwarn: pytest.WarningsRecorder) -> None:
    np.sqrt(Hessian(np.array([0.0]), np.ones((1, 1)), np.zeros((1, 1, 1))))
    assert len(recwarn) == 0


# ---------------------------------------------------- broadcasting / constants
@pytest.mark.req("2.2")
def test_broadcasting_hessian_with_hessian() -> None:
    a, b = Param(np.arange(1.0, 4.0)), Param(np.arange(1.0, 3.0).reshape(2, 1))
    out = hess(a.hessian() * b.hessian())
    assert out.shape == (2, 3)
    assert out.second.shape == (2, 3, N, N)
    check(out, lambda th: a.at(th) * b.at(th))


def test_broadcast_with_plain_constant_larger_than_hessian() -> None:
    a = Param(np.arange(1.0, 4.0))
    out = hess(a.hessian() + np.ones((2, 3)))
    assert out.shape == (2, 3)
    assert out.second.shape == (2, 3, N, N)
    np.testing.assert_array_equal(out.second[1], a.q)


def test_scalar_hessian_broadcasts_against_array() -> None:
    s = Param(2.0)
    arr = np.array([1.0, 2.0, 3.0])
    out = hess(s.hessian() * arr)
    assert out.shape == (3,)
    check(out, lambda th: s.at(th) * arr)


@pytest.mark.req("2.2")
def test_plain_operands_on_either_side_and_unary_operators() -> None:
    p = Param(2.0)
    h = p.hessian()
    check(hess(3 - h), lambda th: 3 - p.at(th))
    check(hess(1 / h), lambda th: 1 / p.at(th))
    check(hess(2.0**h), lambda th: 2.0 ** p.at(th))
    check(hess(-h), lambda th: -p.at(th))
    check(hess(+h), lambda th: p.at(th))
    check(hess(abs(h)), lambda th: abs(p.at(th)))
    check(hess(np.float64(3.0) * h), lambda th: 3.0 * p.at(th))
    check(hess(h.__radd__(1.0)), lambda th: 1.0 + p.at(th))
    check(hess(h - 1.0), lambda th: p.at(th) - 1.0)
    check(hess(h / 2.0), lambda th: p.at(th) / 2.0)
    check(hess(h * 2.0), lambda th: p.at(th) * 2.0)
    check(hess(h + 2.0), lambda th: p.at(th) + 2.0)


# ------------------------------------------------------------------- matmul
MATMUL_SHAPES = [
    ((2, 3), (3, 4)),
    ((3,), (3, 4)),
    ((2, 3), (3,)),
    ((3,), (3,)),
    ((5, 2, 3), (3, 4)),
    ((2, 3), (5, 3, 4)),
    ((5, 1, 2, 3), (4, 3, 4)),
]


@pytest.mark.req("2.2")
@pytest.mark.parametrize(("sa", "sb"), MATMUL_SHAPES)
def test_matmul_matches_finite_differences(sa: tuple[int, ...], sb: tuple[int, ...]) -> None:
    a, b = Param(RNG.normal(size=sa)), Param(RNG.normal(size=sb))
    check(hess(a.hessian() @ b.hessian()), lambda th: a.at(th) @ b.at(th))
    check(hess(a.hessian() @ b.x0), lambda th: a.at(th) @ b.x0)
    check(hess(a.x0 @ b.hessian()), lambda th: a.x0 @ b.at(th))


def test_matmul_errors() -> None:
    one = Param(1.0).hessian()
    with pytest.raises(ValueError, match="matmul"):
        one @ Param(np.ones(3)).hessian()
    with pytest.raises(ValueError):
        Param(np.ones((2, 3))).hessian() @ Param(np.ones((2, 3))).hessian()


# ------------------------------------------------------------- comparisons
@pytest.mark.req("2.3")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_comparisons_use_values_only() -> None:
    a = Hessian(np.array([1.0, 2.0, 3.0]), RNG.normal(size=(3, 1)), RNG.normal(size=(3, 1, 1)))
    b = Hessian(np.array([2.0, 2.0, 2.0]), RNG.normal(size=(3, 1)), RNG.normal(size=(3, 1, 1)))
    np.testing.assert_array_equal(a < b, [True, False, False])
    np.testing.assert_array_equal(a <= b, [True, True, False])
    np.testing.assert_array_equal(a > b, [False, False, True])
    np.testing.assert_array_equal(a >= b, [False, True, True])
    np.testing.assert_array_equal(a == b, [False, True, False])
    np.testing.assert_array_equal(a != b, [True, False, True])
    np.testing.assert_array_equal(a > 1.5, [False, True, True])
    np.testing.assert_array_equal(np.less(1.5, a), [False, True, True])
    for out in (a < b, a == 2.0):
        assert isinstance(out, np.ndarray)
        assert out.dtype == bool
    np.testing.assert_array_equal(np.isfinite(a), [True, True, True])
    np.testing.assert_array_equal(np.isnan(np.log(Hessian(-1.0, [1.0], [[0.0]]))), True)
    with pytest.raises(TypeError):
        hash(a)


# --------------------------------------------------------- mismatched counts
@pytest.mark.req("2.5")
def test_mismatched_parameter_counts_raise_dimension_error() -> None:
    a, b = Param(1.0, n=2).hessian(), Param(1.0, n=3).hessian()
    for f in (lambda: a + b, lambda: a * b, lambda: np.arctan2(a, b), lambda: a**b):
        with pytest.raises(DimensionError) as info:
            f()
        assert info.value.expected == (2,)
        assert info.value.received == (3,)
    with pytest.raises(DimensionError):
        Param(np.ones(3), n=2).hessian() @ Param(np.ones(3), n=3).hessian()
    with pytest.raises(DimensionError):
        lk.concat([Param(np.ones(2), n=2).hessian(), Param(np.ones(2), n=3).hessian()])


# ------------------------------------------------------ unsupported numpy API
@pytest.mark.req("2.2")
def test_unsupported_numpy_functions_raise_type_error() -> None:
    h = Param(np.arange(3.0)).hessian()
    with pytest.raises(TypeError, match="concatenate"):
        np.concatenate([h, h])
    with pytest.raises(TypeError, match="norm"):
        np.linalg.norm(h)
    with pytest.raises(TypeError):
        np.sum(h)
    with pytest.raises(TypeError):
        np.dot(h, h)
    with pytest.raises(TypeError):
        np.asarray(h)
    with pytest.raises(TypeError):
        float(h[0])  # type: ignore[arg-type]


def test_unsupported_ufunc_calls_raise_type_error() -> None:
    h = Param(np.arange(3.0)).hessian()
    with pytest.raises(TypeError):
        np.add.reduce(h)
    with pytest.raises(TypeError):
        np.sin(h, out=np.zeros(3))
    with pytest.raises(TypeError):
        np.floor(h)
    with pytest.raises(TypeError):
        np.hypot(h, h)


def test_mixing_gradient_and_hessian_raises_type_error() -> None:
    h = Param(np.arange(3.0)).hessian()
    g = Gradient(np.arange(3.0), np.ones((3, N)))
    with pytest.raises(TypeError):
        h + g
    with pytest.raises(TypeError):
        g * h
    with pytest.raises(TypeError):
        h @ g


# ------------------------------------------------------------- rule table
def test_every_rule_has_second_derivatives() -> None:
    for ufunc, rule in RULES.items():
        assert rule.second is not None, ufunc
        assert len(rule.second) == rule.nin
        assert all(len(row) == rule.nin for row in rule.second)


def test_rule_second_matches_finite_difference_of_first() -> None:
    x = [np.array(v) for v in (0.7, 1.3)]
    for ufunc, rule in RULES.items():
        if ufunc in (np.arccosh, np.absolute):
            continue
        args = x[: rule.nin]
        assert rule.second is not None
        y = rule.value(*args)
        for i in range(rule.nin):
            for j in range(rule.nin):
                step = 1e-6
                up = [a + (step if k == j else 0.0) for k, a in enumerate(args)]
                dn = [a - (step if k == j else 0.0) for k, a in enumerate(args)]
                f_up = rule.first[i](*up, rule.value(*up))
                f_dn = rule.first[i](*dn, rule.value(*dn))
                ref = (f_up - f_dn) / (2 * step)
                got = rule.second[i][j](*args, y)
                np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8, err_msg=str(ufunc))


# ------------------------------------------------------------ laskin._ops
@pytest.mark.req("17.1")
def test_ops_on_hessian() -> None:
    a, b = Param(np.array([1.0, 2.0, 3.0])), Param(np.array([-2.0, 0.5, 4.0]))
    ha, hb = a.hessian(), b.hessian()
    check(hess(lk.norm(ha)), lambda th: np.linalg.norm(a.at(th)))
    check(hess(lk.dot(ha, hb)), lambda th: np.dot(a.at(th), b.at(th)))
    check(hess(lk.cross(ha, hb)), lambda th: np.cross(a.at(th), b.at(th)))
    check(hess(lk.cross(a.x0, hb)), lambda th: np.cross(a.x0, b.at(th)))
    check(hess(lk.sin(ha)), lambda th: np.sin(a.at(th)))
    check(hess(lk.arctan2(ha, hb)), lambda th: np.arctan2(a.at(th), b.at(th)))


@pytest.mark.req("17.1")
def test_concat_hessian_and_plain_parts() -> None:
    p = Param(np.array([1.0, 2.0, 3.0]))
    h = p.hessian()
    out = hess(lk.concat([h[:2], np.array([9.0]), h[2:]]))
    check(out, lambda th: np.concatenate([p.at(th)[:2], [9.0], p.at(th)[2:]]))
    np.testing.assert_array_equal(out.second[2], 0.0)
    m = Param(np.arange(4.0)).hessian().reshape(2, 2)
    cat = hess(lk.concat([m, m], axis=1))
    assert cat.shape == (2, 4)
    np.testing.assert_array_equal(cat.second[:, 2:], cat.second[:, :2])
    neg = hess(lk.concat([m, m], axis=-1))
    np.testing.assert_array_equal(neg.second, cat.second)


def test_registry_contains_hessian() -> None:
    from laskin._ops import DERIVATIVE_TYPES

    assert Hessian in DERIVATIVE_TYPES


def test_two_body_acceleration_hessian() -> None:
    mu = 3.986004418e14

    def accel(y: Any) -> Any:
        r = y[:3]
        return -mu * r / lk.norm(r) ** 3

    y0 = np.array([7.0e6, 1.0e5, -2.0e5])
    h = Hessian(y0, np.eye(3), np.zeros((3, 3, 3)))
    out = hess(accel(h))
    f0, _, hes = fd_hessian(lambda th: accel(y0 + th), 3, h=10.0)
    np.testing.assert_allclose(out.value, f0, rtol=1e-14)
    np.testing.assert_allclose(out.second, hes, rtol=1e-4, atol=1e-13)
