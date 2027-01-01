"""Unit tests for :mod:`laskin.linalg._solve` (task 3.2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from laskin import linalg
from laskin.diff import Gradient, Hessian, variables
from laskin.errors import DimensionError, SingularMatrixError

RNG = np.random.default_rng(1)
M = 4
A0 = RNG.standard_normal((M, M)) + 4.0 * np.eye(M)
E0, E1 = RNG.standard_normal((M, M)), RNG.standard_normal((M, M))
B0 = RNG.standard_normal(M)
F0, F1 = RNG.standard_normal(M), RNG.standard_normal(M)
BM0 = RNG.standard_normal((M, 2))
G0 = RNG.standard_normal((M, 2))
P0 = np.array([0.3, -0.2])


def build_a(p: Any) -> Any:
    return A0 + p[0] * E0 + p[1] ** 2 * E1 + p[0] * p[1] * E0.T


def build_b(p: Any) -> Any:
    return B0 + p[0] * p[1] * F0 + np.sin(p[1]) * F1


def build_bm(p: Any) -> Any:
    return BM0 + p[0] ** 2 * G0


def central_jac(f: Callable[[Any], Any], p: Any, h: float = 1e-6) -> Any:
    """Central-difference derivative of a plain function; parameter axis last."""
    cols = []
    for k in range(len(p)):
        e = np.zeros(len(p))
        e[k] = h
        cols.append((np.asarray(f(p + e)) - np.asarray(f(p - e))) / (2 * h))
    return np.stack(cols, axis=-1)


def assert_close(actual: Any, expected: Any, tol: float = 1e-6) -> None:
    scale = max(1.0, float(np.max(np.abs(expected))))
    assert float(np.max(np.abs(actual - expected))) <= tol * scale


# ------------------------------------------------------------------ plain input


@pytest.mark.req("1.1")
def test_solve_plain_residual_and_type() -> None:
    x = linalg.solve(A0, B0)
    assert type(x) is np.ndarray
    assert np.linalg.norm(A0 @ x - B0) / np.linalg.norm(B0) < 1e-12


@pytest.mark.req("1.1")
def test_solve_plain_matrix_rhs() -> None:
    x = linalg.solve(A0, BM0)
    assert x.shape == (M, 2)
    assert np.linalg.norm(A0 @ x - BM0) / np.linalg.norm(BM0) < 1e-12


@pytest.mark.req("1.1")
def test_inv_and_det_plain() -> None:
    i = linalg.inv(A0)
    assert type(i) is np.ndarray
    np.testing.assert_allclose(i @ A0, np.eye(M), atol=1e-12)
    d = linalg.det(A0)
    assert isinstance(d, float)
    assert d == pytest.approx(np.linalg.det(A0), rel=1e-12)


@pytest.mark.req("1.1")
def test_det_sign_from_row_swap() -> None:
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert linalg.det(a) == pytest.approx(-1.0)


@pytest.mark.req("17.2")
def test_plain_input_creates_no_derivative_objects() -> None:
    for out in (linalg.solve(A0, B0), linalg.inv(A0), linalg.det(A0)):
        assert not isinstance(out, Gradient | Hessian)


@pytest.mark.req("1.2")
def test_singular_raises() -> None:
    s = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(SingularMatrixError):
        linalg.solve(s, [1.0, 1.0])
    with pytest.raises(SingularMatrixError):
        linalg.inv(s)
    with pytest.raises(SingularMatrixError):
        linalg.inv(np.zeros((3, 3)))


@pytest.mark.req("1.2")
def test_singular_with_derivatives_raises() -> None:
    p = variables([1.0, 2.0])
    s = np.array([[1.0, 2.0], [2.0, 4.0]]) + 0.0 * p[0]
    with pytest.raises(SingularMatrixError):
        linalg.solve(s, np.array([1.0, 1.0]))
    with pytest.raises(SingularMatrixError):
        linalg.det(s)


@pytest.mark.req("1.2")
def test_det_of_singular_plain_is_zero() -> None:
    assert linalg.det(np.array([[1.0, 2.0], [2.0, 4.0]])) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.req("17.7")
def test_shape_errors() -> None:
    with pytest.raises(DimensionError):
        linalg.solve(A0, np.ones(M + 1))
    with pytest.raises(DimensionError):
        linalg.solve(np.ones((M, M + 1)), np.ones(M))
    with pytest.raises(DimensionError):
        linalg.solve(np.ones(M), np.ones(M))
    with pytest.raises(DimensionError):
        linalg.solve(A0, np.ones((M, 2, 2)))
    with pytest.raises(DimensionError):
        linalg.inv(np.ones((2, 3)))
    with pytest.raises(DimensionError):
        linalg.det(np.ones((2, 3)))


@pytest.mark.req("17.7")
def test_shape_errors_with_derivatives() -> None:
    p = variables(P0)
    with pytest.raises(DimensionError):
        linalg.solve(build_a(p), np.ones(M + 1))


@pytest.mark.req("2.5")
def test_parameter_count_mismatch() -> None:
    pa = variables(P0)
    pb = variables([1.0, 2.0, 3.0])
    with pytest.raises(DimensionError):
        linalg.solve(build_a(pa), B0 + pb[0] * F0)


def test_gradient_hessian_mix_and_complex_rejected() -> None:
    g = variables(P0)
    h = variables(P0, order=2)
    with pytest.raises(TypeError):
        linalg.solve(build_a(g), build_b(h))
    with pytest.raises(TypeError):
        linalg.solve(build_a(g), B0.astype(complex) * 1j)


def test_non_finite_rejected() -> None:
    a = A0.copy()
    a[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        linalg.solve(a, B0)


# -------------------------------------------------------- first-order derivatives


@pytest.mark.req("1.3")
@pytest.mark.parametrize("which", ["a", "b", "both"])
def test_solve_gradient_matches_central_differences(which: str) -> None:
    def f(p: Any) -> Any:
        a = build_a(p) if which in ("a", "both") else A0
        b = build_b(p) if which in ("b", "both") else B0
        return linalg.solve(a, b)

    out = f(variables(P0))
    assert isinstance(out, Gradient)
    assert_close(out.value, f(P0))
    assert_close(out.deriv, central_jac(f, P0))


@pytest.mark.req("1.3")
def test_solve_gradient_matrix_rhs() -> None:
    def f(p: Any) -> Any:
        return linalg.solve(build_a(p), build_bm(p))

    out = f(variables(P0))
    assert out.shape == (M, 2)
    assert_close(out.deriv, central_jac(f, P0))


@pytest.mark.req("1.3")
def test_inv_gradient() -> None:
    def f(p: Any) -> Any:
        return linalg.inv(build_a(p))

    out = f(variables(P0))
    assert isinstance(out, Gradient)
    assert_close(out.deriv, central_jac(f, P0))


@pytest.mark.req("1.3")
def test_det_gradient() -> None:
    def f(p: Any) -> Any:
        return linalg.det(build_a(p))

    out = f(variables(P0))
    assert isinstance(out, Gradient)
    assert out.shape == ()
    assert_close(out.value, f(P0))
    assert_close(out.deriv, central_jac(f, P0), tol=1e-5)


# ------------------------------------------------------- second-order derivatives


@pytest.mark.req("1.3")
@pytest.mark.parametrize("which", ["a", "b", "both"])
def test_solve_hessian(which: str) -> None:
    def f(p: Any) -> Any:
        a = build_a(p) if which in ("a", "both") else A0
        b = build_b(p) if which in ("b", "both") else B0
        return linalg.solve(a, b)

    out = f(variables(P0, order=2))
    assert isinstance(out, Hessian)
    first = f(variables(P0))
    assert_close(out.value, first.value, tol=1e-14)
    assert_close(out.deriv, first.deriv, tol=1e-14)
    # second derivatives: central difference of the first-order result
    expected = central_jac(lambda p: f(variables(p)).deriv, P0)  # shape (M, n, n)
    assert_close(out.second, expected, tol=1e-6)
    np.testing.assert_allclose(out.second, out.second.swapaxes(-1, -2), atol=1e-12)


@pytest.mark.req("1.3")
def test_inv_hessian() -> None:
    def f(p: Any) -> Any:
        return linalg.inv(build_a(p))

    out = f(variables(P0, order=2))
    expected = central_jac(lambda p: f(variables(p)).deriv, P0)
    assert_close(out.second, expected, tol=1e-6)


@pytest.mark.req("1.3")
def test_det_hessian() -> None:
    def f(p: Any) -> Any:
        return linalg.det(build_a(p))

    out = f(variables(P0, order=2))
    assert isinstance(out, Hessian)
    expected = central_jac(lambda p: f(variables(p)).deriv, P0)
    assert_close(out.second, expected, tol=1e-6)
    assert_close(out.deriv, f(variables(P0)).deriv, tol=1e-13)
