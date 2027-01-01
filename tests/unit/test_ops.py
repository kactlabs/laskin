"""Unit tests for :mod:`laskin._ops` (task 2.2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient
from laskin.errors import DimensionError

ELEMENTARY_UNARY = [
    ("sin", np.sin, 0.7),
    ("cos", np.cos, 0.7),
    ("tan", np.tan, 0.7),
    ("arcsin", np.arcsin, 0.3),
    ("arccos", np.arccos, 0.3),
    ("arctan", np.arctan, 0.3),
    ("sinh", np.sinh, 0.7),
    ("cosh", np.cosh, 0.7),
    ("tanh", np.tanh, 0.7),
    ("arcsinh", np.arcsinh, 0.7),
    ("arccosh", np.arccosh, 1.7),
    ("arctanh", np.arctanh, 0.3),
    ("sqrt", np.sqrt, 2.0),
    ("exp", np.exp, 0.7),
    ("log", np.log, 2.0),
    ("square", np.square, 0.7),
    ("absolute", np.absolute, -0.7),
]


def identity_vars(x: Any) -> Gradient:
    """Gradient of the variables themselves: deriv is the identity."""
    v = np.asarray(x, dtype=float)
    return Gradient(v, np.eye(v.size).reshape(*v.shape, v.size))


def fd_jacobian(f: Callable[[Any], Any], x: Any, h: float = 1e-6) -> NDArray[np.float64]:
    """Central-difference Jacobian of ``f`` at a 1-D ``x``, shape ``out.shape + (n,)``."""
    x = np.asarray(x, dtype=float)
    cols = []
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = h
        cols.append((np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * h))
    return np.stack(cols, axis=-1)


def as_grad(x: Any) -> Gradient:
    assert isinstance(x, Gradient)
    return x


@pytest.fixture
def forbid_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any construction of a derivative object fail the test (Requirement 17.2)."""

    def boom(*_: Any, **__: Any) -> None:
        raise AssertionError("a derivative object was created for plain input")

    monkeypatch.setattr(Gradient, "__init__", boom)


# ---------------------------------------------------------------- re-export
def test_reexported_from_package() -> None:
    for name in ("norm", "dot", "cross", "concat", "sin", "cos", "sqrt", "exp", "log", "arctan2"):
        assert callable(getattr(lk, name))
        assert name in lk.__all__


# -------------------------------------------------------------- elementary
@pytest.mark.req("17.1")
@pytest.mark.parametrize(("name", "ufunc", "x0"), ELEMENTARY_UNARY)
def test_elementary_on_gradient_matches_finite_difference(
    name: str, ufunc: np.ufunc, x0: float
) -> None:
    fn = getattr(lk, name)
    g = as_grad(fn(identity_vars([x0, x0 + 0.1])))
    np.testing.assert_allclose(g.value, ufunc([x0, x0 + 0.1]))
    ref = fd_jacobian(lambda x: ufunc(x), [x0, x0 + 0.1])
    np.testing.assert_allclose(g.deriv, ref, rtol=1e-6, atol=1e-8)


@pytest.mark.req("17.1")
def test_arctan2_on_gradient() -> None:
    g = as_grad(lk.arctan2(identity_vars([0.4, 1.3])[0], identity_vars([0.4, 1.3])[1]))
    ref = fd_jacobian(lambda x: np.arctan2(x[0], x[1]), [0.4, 1.3])
    np.testing.assert_allclose(g.deriv, ref, rtol=1e-6)
    assert lk.atan2 is lk.arctan2


@pytest.mark.req("17.2")
@pytest.mark.parametrize(("name", "ufunc", "x0"), ELEMENTARY_UNARY)
def test_elementary_plain_is_numpy(
    name: str, ufunc: np.ufunc, x0: float, forbid_gradient: None
) -> None:
    fn = getattr(lk, name)
    out = fn([x0, x0 + 0.1])
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, ufunc([x0, x0 + 0.1]))
    assert fn(x0) == ufunc(x0)


# --------------------------------------------------------------------- norm
@pytest.mark.req("17.1")
def test_norm_gradient() -> None:
    x0 = np.array([3.0, -4.0, 12.0])
    g = as_grad(lk.norm(identity_vars(x0)))
    assert g.shape == ()
    assert g.value == pytest.approx(13.0)
    np.testing.assert_allclose(g.deriv, x0 / 13.0)


@pytest.mark.req("17.1")
def test_norm_axis_gradient() -> None:
    x0 = np.arange(1.0, 7.0).reshape(2, 3)
    g = as_grad(lk.norm(identity_vars(x0.ravel()).reshape(2, 3), axis=-1))
    np.testing.assert_allclose(g.value, np.linalg.norm(x0, axis=-1))
    ref = fd_jacobian(lambda x: np.linalg.norm(x.reshape(2, 3), axis=-1), x0.ravel())
    np.testing.assert_allclose(g.deriv, ref, rtol=1e-6)


@pytest.mark.req("17.2")
def test_norm_plain(forbid_gradient: None) -> None:
    assert lk.norm([3.0, 4.0]) == pytest.approx(5.0)
    x = np.arange(6.0).reshape(2, 3)
    np.testing.assert_allclose(lk.norm(x, axis=-1), np.linalg.norm(x, axis=-1))
    assert lk.norm(x) == pytest.approx(np.linalg.norm(x))


def test_norm_other_axis_raises_for_plain_and_gradient() -> None:
    with pytest.raises(ValueError, match="last axis"):
        lk.norm(np.ones((2, 3)), axis=0)
    with pytest.raises(ValueError, match="last axis"):
        lk.norm(identity_vars(np.ones(6)).reshape(2, 3), axis=0)


# ---------------------------------------------------------------------- dot
@pytest.mark.req("17.1")
def test_dot_gradient_both_and_mixed() -> None:
    a0, b0 = np.array([1.0, 2.0, 3.0]), np.array([-2.0, 0.5, 4.0])
    x0 = np.concatenate([a0, b0])
    v = identity_vars(x0)
    g = as_grad(lk.dot(v[:3], v[3:]))
    ref = fd_jacobian(lambda x: np.dot(x[:3], x[3:]), x0)
    np.testing.assert_allclose(g.deriv, ref, rtol=1e-6)
    # plain operand is a constant
    g2 = as_grad(lk.dot(v[:3], b0))
    np.testing.assert_allclose(g2.deriv[:3], b0)
    np.testing.assert_allclose(g2.deriv[3:], 0.0)
    g3 = as_grad(lk.dot(a0, v[3:]))
    np.testing.assert_allclose(g3.deriv[3:], a0)


@pytest.mark.req("17.2")
def test_dot_plain(forbid_gradient: None) -> None:
    assert lk.dot([1.0, 2.0], [3.0, 4.0]) == pytest.approx(11.0)
    m = np.arange(4.0).reshape(2, 2)
    np.testing.assert_allclose(lk.dot(m, m), m @ m)


@pytest.mark.req("17.7")
def test_dot_shape_mismatch_is_dimension_error() -> None:
    with pytest.raises(DimensionError):
        lk.dot(np.ones(3), np.ones(4))
    with pytest.raises(DimensionError):
        lk.dot(identity_vars(np.ones(3)), np.ones(4))


# -------------------------------------------------------------------- cross
@pytest.mark.req("17.1")
def test_cross_gradient() -> None:
    x0 = np.array([1.0, 2.0, 3.0, -2.0, 0.5, 4.0])
    v = identity_vars(x0)
    g = as_grad(lk.cross(v[:3], v[3:]))
    np.testing.assert_allclose(g.value, np.cross(x0[:3], x0[3:]))
    ref = fd_jacobian(lambda x: np.cross(x[:3], x[3:]), x0)
    np.testing.assert_allclose(g.deriv, ref, rtol=1e-6, atol=1e-9)
    # mixed with a plain vector
    g2 = as_grad(lk.cross(x0[:3], v[3:]))
    np.testing.assert_allclose(g2.deriv, ref * np.r_[np.zeros(3), np.ones(3)], atol=1e-9)


@pytest.mark.req("17.2")
def test_cross_plain(forbid_gradient: None) -> None:
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(lk.cross(a, b), [0.0, 0.0, 1.0])


@pytest.mark.req("17.7")
def test_cross_requires_3_vectors() -> None:
    with pytest.raises(DimensionError):
        lk.cross(np.ones(2), np.ones(2))
    with pytest.raises(DimensionError):
        lk.cross(identity_vars(np.ones(3)), np.ones(4))


# ------------------------------------------------------------------- concat
@pytest.mark.req("17.1")
def test_concat_gradient_and_plain_parts() -> None:
    v = identity_vars([1.0, 2.0, 3.0])
    out = as_grad(lk.concat([v[:2], np.array([9.0]), v[2:]]))
    np.testing.assert_allclose(out.value, [1.0, 2.0, 9.0, 3.0])
    expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]], dtype=float)
    np.testing.assert_allclose(out.deriv, expected)


@pytest.mark.req("17.1")
def test_concat_scalars_and_axis() -> None:
    v = identity_vars([1.0, 2.0])
    out = as_grad(lk.concat([v[0:1], v[1:2]]))
    np.testing.assert_allclose(out.deriv, np.eye(2))
    m = identity_vars(np.arange(4.0)).reshape(2, 2)
    cat = as_grad(lk.concat([m, m], axis=1))
    assert cat.shape == (2, 4)
    np.testing.assert_allclose(cat.value, np.concatenate([m.value, m.value], axis=1))
    np.testing.assert_allclose(cat.deriv[:, 2:], cat.deriv[:, :2])


@pytest.mark.req("17.2")
def test_concat_plain(forbid_gradient: None) -> None:
    out = lk.concat([[1.0, 2.0], np.array([3.0])])
    np.testing.assert_allclose(out, [1.0, 2.0, 3.0])
    assert isinstance(out, np.ndarray)


@pytest.mark.req("17.7")
def test_concat_errors() -> None:
    v = identity_vars([1.0, 2.0])
    with pytest.raises(DimensionError):
        lk.concat([v, np.ones((2, 2))])
    with pytest.raises(DimensionError):
        lk.concat([v, Gradient(np.ones(2), np.ones((2, 5)))])
    with pytest.raises(ValueError, match="at least one"):
        lk.concat([])
    with pytest.raises(ValueError, match="dimension"):
        lk.concat([1.0, 2.0])
    with pytest.raises(ValueError, match="out of range"):
        lk.concat([[1.0], [2.0]], axis=1)
    with pytest.raises(ValueError, match="1-D and 2-D"):
        lk.dot(np.ones((2, 2, 2)), np.ones(2))


def test_numpy_concatenate_still_raises() -> None:
    v = identity_vars([1.0, 2.0])
    with pytest.raises(TypeError):
        np.concatenate([v, v])


# --------------------------------------------- one function, plain and Gradient
def two_body(y: Any) -> Any:
    mu = 3.986004418e14
    r, v = y[:3], y[3:]
    return lk.concat([v, -mu * r / lk.norm(r) ** 3])


@pytest.mark.req("17.1")
def test_same_function_plain_and_gradient() -> None:
    y0 = np.array([7.0e6, 1.0e5, -2.0e5, 10.0, 7500.0, 30.0])
    plain = two_body(y0)
    g = as_grad(two_body(identity_vars(y0)))
    np.testing.assert_allclose(g.value, plain, rtol=1e-14)
    ref = fd_jacobian(two_body, y0, h=1.0)
    np.testing.assert_allclose(g.deriv, ref, rtol=1e-5, atol=1e-12)


@pytest.mark.req("17.2")
def test_same_function_plain_creates_no_derivative(forbid_gradient: None) -> None:
    out = two_body(np.array([7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0]))
    assert isinstance(out, np.ndarray)


# ------------------------------------------------------------------ dispatch
def test_registry_contains_gradient() -> None:
    from laskin._ops import DERIVATIVE_TYPES

    assert Gradient in DERIVATIVE_TYPES


def test_concat_mixed_derivative_types_raises_type_error() -> None:
    from laskin.diff import Hessian

    g = Gradient(np.ones(2), np.ones((2, 2)))
    h = Hessian(np.ones(2), np.ones((2, 2)), np.zeros((2, 2, 2)))
    with pytest.raises(TypeError, match="different derivative types"):
        lk.concat([g, h])
