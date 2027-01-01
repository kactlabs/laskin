"""Unit tests for :class:`laskin.diff.Gradient`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.diff import Gradient
from laskin.errors import DimensionError

RNG = np.random.default_rng(12345)


def make(value: Any, n: int = 3) -> Gradient:
    """Gradient whose derivative w.r.t. parameter k is a fixed random array."""
    v = np.asarray(value, dtype=float)
    return Gradient(v, RNG.normal(size=(*v.shape, n)))


def grad(x: Any) -> Gradient:
    """Assert ``x`` is a Gradient (NumPy stubs type ufunc results as ndarray)."""
    assert isinstance(x, Gradient)
    return x


def complex_step(f: Callable[..., Any], g: Gradient) -> NDArray[np.float64]:
    """Reference derivative of an elementwise ``f`` via the complex-step method."""
    h = 1e-30
    cols = [np.imag(f(g.value + 1j * h * g.deriv[..., k])) / h for k in range(g.n)]
    return np.stack(cols, axis=-1)


# ------------------------------------------------------------------ storage
@pytest.mark.req("2.1")
def test_storage_shapes() -> None:
    g = Gradient(np.zeros((2, 3)), np.zeros((2, 3, 4)))
    assert g.shape == (2, 3)
    assert g.ndim == 2
    assert g.size == 6
    assert g.n == 4
    assert g.jacobian is g.deriv


def test_scalar_storage() -> None:
    g = Gradient(2.0, [1.0, 0.0])
    assert g.shape == ()
    assert g.deriv.shape == (2,)


@pytest.mark.req("17.7")
def test_bad_deriv_shape_raises_dimension_error() -> None:
    with pytest.raises(DimensionError):
        Gradient(np.zeros(3), np.zeros((2, 4)))
    with pytest.raises(DimensionError):
        Gradient(np.zeros(3), 1.0)


def test_transpose_and_reshape() -> None:
    g = make(np.arange(6.0).reshape(2, 3))
    t = g.T
    assert t.shape == (3, 2)
    np.testing.assert_array_equal(t.deriv[1, 0], g.deriv[0, 1])
    r = g.reshape(3, 2)
    assert r.shape == (3, 2)
    assert r.deriv.shape == (3, 2, 3)
    assert g.reshape((6,)).shape == (6,)


def test_len_and_iter() -> None:
    g = make(np.arange(4.0))
    assert len(g) == 4
    items = list(g)
    assert len(items) == 4
    np.testing.assert_array_equal(items[2].deriv, g.deriv[2])
    with pytest.raises(TypeError):
        len(make(1.0))
    with pytest.raises(TypeError):
        iter(make(1.0))


def test_repr() -> None:
    assert repr(Gradient(1.0, [1.0])).startswith("Gradient(")


# ----------------------------------------------------------------- indexing
def test_indexing_variants() -> None:
    g = make(np.arange(12.0).reshape(3, 4))
    np.testing.assert_array_equal(g[1].value, g.value[1])
    np.testing.assert_array_equal(g[1].deriv, g.deriv[1])
    elem = g[2, 3]
    assert elem.shape == ()
    np.testing.assert_array_equal(elem.deriv, g.deriv[2, 3])
    col = g[..., 1]
    assert col.shape == (3,)
    np.testing.assert_array_equal(col.deriv, g.deriv[:, 1, :])
    sl = g[:, 1:3]
    assert sl.deriv.shape == (3, 2, 3)
    mask = g.value > 5
    sel = g[mask]
    np.testing.assert_array_equal(sel.deriv, g.deriv[mask])
    fancy = g[[0, 2]]
    np.testing.assert_array_equal(fancy.deriv, g.deriv[[0, 2]])
    assert g[None].shape == (1, 3, 4)


def test_index_out_of_range() -> None:
    with pytest.raises(IndexError):
        make(np.arange(3.0))[3]


# ------------------------------------------------------ derivative accuracy
UNARY: list[tuple[str, Callable[[Any], Any], float, float]] = [
    ("negative", np.negative, -2.0, 2.0),
    ("positive", np.positive, -2.0, 2.0),
    ("square", np.square, -2.0, 2.0),
    ("reciprocal", np.reciprocal, 0.5, 3.0),
    ("sqrt", np.sqrt, 0.2, 4.0),
    ("exp", np.exp, -2.0, 2.0),
    ("log", np.log, 0.2, 4.0),
    ("sin", np.sin, -3.0, 3.0),
    ("cos", np.cos, -3.0, 3.0),
    ("tan", np.tan, -1.2, 1.2),
    ("arcsin", np.arcsin, -0.9, 0.9),
    ("arccos", np.arccos, -0.9, 0.9),
    ("arctan", np.arctan, -3.0, 3.0),
    ("sinh", np.sinh, -2.0, 2.0),
    ("cosh", np.cosh, -2.0, 2.0),
    ("tanh", np.tanh, -2.0, 2.0),
    ("arcsinh", np.arcsinh, -3.0, 3.0),
    ("arccosh", np.arccosh, 1.2, 4.0),
    ("arctanh", np.arctanh, -0.9, 0.9),
]


@pytest.mark.req("2.1")
@pytest.mark.parametrize(("name", "f", "lo", "hi"), UNARY, ids=[u[0] for u in UNARY])
def test_unary_rules_match_complex_step(
    name: str, f: Callable[[Any], Any], lo: float, hi: float
) -> None:
    g = make(np.linspace(lo, hi, 7))
    out = grad(f(g))
    np.testing.assert_allclose(out.value, f(g.value), rtol=1e-15, atol=0)
    np.testing.assert_allclose(out.deriv, complex_step(f, g), rtol=1e-12, atol=1e-13)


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
def test_binary_rules_match_complex_step(name: str, f: Callable[[Any, Any], Any]) -> None:
    a = make(np.linspace(0.5, 2.5, 5))
    b = make(np.linspace(1.5, 0.7, 5))
    out = grad(f(a, b))
    np.testing.assert_allclose(out.value, f(a.value, b.value), rtol=1e-15)
    h = 1e-30
    if name == "arctan2":  # np.arctan2 has no complex form: use central differences
        eps = 1e-6
        cols = [
            (
                f(a.value + eps * a.deriv[..., k], b.value + eps * b.deriv[..., k])
                - f(a.value - eps * a.deriv[..., k], b.value - eps * b.deriv[..., k])
            )
            / (2 * eps)
            for k in range(3)
        ]
        np.testing.assert_allclose(out.deriv, np.stack(cols, axis=-1), rtol=1e-8, atol=1e-9)
        return
    cols = [
        np.imag(f(a.value + 1j * h * a.deriv[..., k], b.value + 1j * h * b.deriv[..., k])) / h
        for k in range(3)
    ]
    np.testing.assert_allclose(out.deriv, np.stack(cols, axis=-1), rtol=1e-12, atol=1e-13)


def test_arctan2_analytic() -> None:
    y = Gradient(1.0, [1.0, 0.0])
    x = Gradient(2.0, [0.0, 1.0])
    out = grad(np.arctan2(y, x))
    np.testing.assert_allclose(out.deriv, [2.0 / 5.0, -1.0 / 5.0], rtol=1e-15)


def test_abs_analytic() -> None:
    g = Gradient(np.array([-2.0, 3.0]), np.array([[1.0], [1.0]]))
    out = abs(g)
    np.testing.assert_array_equal(out.value, [2.0, 3.0])
    np.testing.assert_array_equal(out.deriv[:, 0], [-1.0, 1.0])
    np.testing.assert_array_equal(grad(np.absolute(g)).value, [2.0, 3.0])


def test_power_cases() -> None:
    x = Gradient(np.array([0.0, 2.0]), np.ones((2, 1)))
    np.testing.assert_array_equal((x**0).deriv[:, 0], [0.0, 0.0])
    np.testing.assert_array_equal((x**2).deriv[:, 0], [0.0, 4.0])
    e = Gradient(3.0, [1.0])
    np.testing.assert_allclose((2.0**e).deriv, [8.0 * np.log(2.0)], rtol=1e-15)
    np.testing.assert_allclose(
        grad(np.array([2.0, 3.0]) ** e).deriv[:, 0], [8.0 * np.log(2), 27.0 * np.log(3)]
    )


@pytest.mark.req("2.4")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_undefined_derivatives_are_non_finite_with_correct_value() -> None:
    g = Gradient(np.array([0.0]), np.ones((1, 1)))
    s = grad(np.sqrt(g))
    assert s.value[0] == 0.0
    assert not np.isfinite(s.deriv).any()
    lg = grad(np.log(g))
    assert lg.value[0] == -np.inf
    assert not np.isfinite(lg.deriv).any()
    a = grad(abs(g))
    assert a.value[0] == 0.0
    assert not np.isfinite(a.deriv).any()
    d = grad(1.0 / g)
    assert not np.isfinite(d.value).any()
    a1 = grad(np.arcsin(Gradient(1.0, [1.0])))
    assert a1.value == pytest.approx(np.pi / 2)
    assert not np.isfinite(a1.deriv).any()


def test_no_warnings_from_singular_derivatives(recwarn: pytest.WarningsRecorder) -> None:
    np.sqrt(Gradient(np.array([0.0]), np.ones((1, 1))))
    assert len(recwarn) == 0


# ---------------------------------------------------- broadcasting / constants
@pytest.mark.req("2.2")
def test_broadcasting_gradient_with_gradient() -> None:
    a = make(np.arange(3.0))  # (3,)
    b = make(np.arange(2.0).reshape(2, 1))  # (2, 1)
    out = a * b
    assert out.shape == (2, 3)
    assert out.deriv.shape == (2, 3, 3)
    for i in range(2):
        for j in range(3):
            expected = a.value[j] * b.deriv[i, 0] + b.value[i, 0] * a.deriv[j]
            np.testing.assert_allclose(out.deriv[i, j], expected, rtol=1e-14)


def test_broadcast_with_plain_constant_larger_than_gradient() -> None:
    a = make(np.arange(3.0))
    c = np.ones((2, 3))
    out = a + c
    assert out.shape == (2, 3)
    assert out.deriv.shape == (2, 3, 3)
    np.testing.assert_array_equal(out.deriv[1], a.deriv)


def test_scalar_gradient_broadcasts_against_array() -> None:
    s = make(2.0)
    arr = np.array([1.0, 2.0, 3.0])
    out = s * arr
    assert out.shape == (3,)
    np.testing.assert_allclose(out.deriv, arr[:, None] * s.deriv[None, :])


@pytest.mark.req("2.2")
def test_plain_operands_are_constants_on_either_side() -> None:
    g = Gradient(2.0, [1.0])
    arr = np.array([1.0, 2.0])
    for out in (
        arr * g,
        g * arr,
        np.float64(3.0) * g,
        3 * g,
        g.__radd__([1.0, 2.0]),
    ):
        assert isinstance(out, Gradient)
    np.testing.assert_array_equal(grad(arr * g).deriv[:, 0], arr)
    np.testing.assert_array_equal(grad(3 - g).deriv, [-1.0])
    np.testing.assert_array_equal(grad(1 / g).deriv, [-0.25])
    np.testing.assert_array_equal(grad(-g).deriv, [-1.0])
    np.testing.assert_array_equal(grad(+g).deriv, [1.0])


def test_int_input_is_converted_to_float() -> None:
    g = Gradient(2, [1])
    assert g.value.dtype == np.float64
    assert (g**2).value == 4.0


# ------------------------------------------------------------------- matmul
def matmul_reference(
    a: Gradient | NDArray[np.float64], b: Gradient | NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-parameter product rule, evaluated one parameter at a time."""
    av, bv = (x.value if isinstance(x, Gradient) else x for x in (a, b))
    n = (a if isinstance(a, Gradient) else b).n  # type: ignore[union-attr]
    cols = []
    for k in range(n):
        term = np.zeros(np.matmul(av, bv).shape)
        if isinstance(a, Gradient):
            term = term + np.matmul(a.deriv[..., k], bv)
        if isinstance(b, Gradient):
            term = term + np.matmul(av, b.deriv[..., k])
        cols.append(term)
    return np.stack(cols, axis=-1)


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
def test_matmul_product_rule(sa: tuple[int, ...], sb: tuple[int, ...]) -> None:
    a, b = make(RNG.normal(size=sa)), make(RNG.normal(size=sb))
    pa, pb = RNG.normal(size=sa), RNG.normal(size=sb)
    for x, y in ((a, b), (a, pb), (pa, b)):
        out = x @ y
        assert isinstance(out, Gradient)
        ref = matmul_reference(x, y)
        assert out.deriv.shape == ref.shape
        np.testing.assert_allclose(out.deriv, ref, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose((a @ b).value, a.value @ b.value)


def test_matmul_errors() -> None:
    with pytest.raises(ValueError, match="matmul"):
        make(1.0) @ make(np.ones(3))
    with pytest.raises(ValueError):
        make(np.ones((2, 3))) @ make(np.ones((2, 3)))


# ------------------------------------------------------------- comparisons
@pytest.mark.req("2.3")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_comparisons_use_values_only() -> None:
    a = Gradient(np.array([1.0, 2.0, 3.0]), np.array([[9.0], [0.0], [-1.0]]))
    b = Gradient(np.array([2.0, 2.0, 2.0]), np.array([[0.0], [5.0], [0.0]]))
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
    np.testing.assert_array_equal(np.isnan(np.log(Gradient(-1.0, [1.0]))), True)
    with pytest.raises(TypeError):
        hash(a)


# --------------------------------------------------------- mismatched counts
@pytest.mark.req("2.5")
def test_mismatched_parameter_counts_raise_dimension_error() -> None:
    a, b = make(1.0, n=2), make(1.0, n=3)
    for f in (lambda: a + b, lambda: a * b, lambda: np.arctan2(a, b), lambda: a**b):
        with pytest.raises(DimensionError) as info:
            f()
        assert info.value.expected == (2,)
        assert info.value.received == (3,)
    with pytest.raises(DimensionError):
        make(np.ones(3), n=2) @ make(np.ones(3), n=3)


# ------------------------------------------------------ unsupported numpy API
@pytest.mark.req("2.2")
def test_unsupported_numpy_functions_raise_type_error() -> None:
    g = make(np.arange(3.0))
    with pytest.raises(TypeError, match="concatenate"):
        np.concatenate([g, g])
    with pytest.raises(TypeError, match="norm"):
        np.linalg.norm(g)
    with pytest.raises(TypeError):
        np.sum(g)
    with pytest.raises(TypeError):
        np.dot(g, g)
    with pytest.raises(TypeError):
        np.asarray(g)
    with pytest.raises(TypeError):
        np.array(g, dtype=float)
    with pytest.raises(TypeError):
        float(g[0])  # type: ignore[arg-type]


def test_unsupported_ufunc_calls_raise_type_error() -> None:
    g = make(np.arange(3.0))
    with pytest.raises(TypeError):
        np.add.reduce(g)
    with pytest.raises(TypeError):
        np.add.accumulate(g)
    with pytest.raises(TypeError):
        np.sin(g, out=np.zeros(3))
    with pytest.raises(TypeError):
        np.floor(g)  # no rule: must not silently drop derivatives
    with pytest.raises(TypeError):
        np.hypot(g, g)


def test_rule_table_shape() -> None:
    from laskin.diff._rules import RULES

    assert all(len(rule.first) == rule.nin for rule in RULES.values())
