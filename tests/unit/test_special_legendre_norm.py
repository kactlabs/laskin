"""Tests for normalized associated Legendre functions and special-function derivatives.

Task 20.2, Requirements 14.2 and 14.3.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.special as sp

import laskin as lk
from laskin.diff import Gradient, Hessian
from laskin.special import (
    assoc_legendre_p,
    assoc_legendre_pnorm,
    bessel_j,
    erf,
    erfc,
    erfcinv,
    erfinv,
    gamma,
    gammaln,
)


def _norm_factor(n: int, m: int) -> float:
    delta = 1.0 if m == 0 else 2.0
    return math.exp(
        0.5
        * (
            math.log(delta)
            + math.log(2 * n + 1)
            + math.lgamma(n - m + 1)
            - math.lgamma(n + m + 1)
        )
    )


# --- Requirement 14.2: values ---------------------------------------------------------------
@pytest.mark.req("14.2")
def test_known_low_degree_values() -> None:
    x = 0.3
    u = math.sqrt(1 - x * x)
    assert assoc_legendre_pnorm(0, 0, x) == pytest.approx(1.0, rel=1e-15)
    assert assoc_legendre_pnorm(1, 0, x) == pytest.approx(math.sqrt(3) * x, rel=1e-14)
    assert assoc_legendre_pnorm(1, 1, x) == pytest.approx(math.sqrt(3) * u, rel=1e-14)
    assert assoc_legendre_pnorm(2, 0, x) == pytest.approx(
        math.sqrt(5) * 0.5 * (3 * x * x - 1), rel=1e-14
    )
    assert assoc_legendre_pnorm(2, 1, x) == pytest.approx(
        math.sqrt(15) * x * u, rel=1e-14
    )
    assert assoc_legendre_pnorm(2, 2, x) == pytest.approx(
        math.sqrt(15) / 2 * (1 - x * x), rel=1e-14
    )


@pytest.mark.req("14.2")
def test_matches_scipy_for_low_degree() -> None:
    xs = np.linspace(-0.99, 0.99, 15)
    for n in range(0, 21):
        for m in range(0, n + 1):
            # scipy's lpmv carries the Condon-Shortley phase; the normalized form does not.
            expected = _norm_factor(n, m) * (-1.0) ** m * sp.lpmv(m, n, xs)
            got = assoc_legendre_pnorm(n, m, xs)
            np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-13)


@pytest.mark.req("14.2")
def test_matches_unnormalized_function_of_this_package() -> None:
    assert assoc_legendre_pnorm(5, 3, 0.2) == pytest.approx(
        _norm_factor(5, 3) * (-1.0) ** 3 * assoc_legendre_p(5, 3, 0.2), rel=1e-13
    )


@pytest.mark.req("14.2")
def test_broadcasts_and_returns_float_for_scalars() -> None:
    assert isinstance(assoc_legendre_pnorm(3, 2, 0.5), float)
    out = assoc_legendre_pnorm([2, 3, 4], 1, [[0.1], [0.2]])
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(float(assoc_legendre_pnorm(4, 1, 0.2)), rel=1e-15)


@pytest.mark.req("14.2")
@pytest.mark.parametrize("m", [0, 1, 2, 7, 100, 180, 359, 360])
def test_orthonormality_at_degree_360(m: int) -> None:
    # Gauss-Legendre with 400 nodes integrates polynomials up to degree 799 exactly, and
    # P_nm**2 is a polynomial of degree 2n <= 720. Full normalization means the integral
    # over [-1, 1] of P_nm**2 is 2 (m = 0) or 4 (m > 0).
    nodes, weights = np.polynomial.legendre.leggauss(400)
    expected = 2.0 if m == 0 else 4.0
    for n in sorted({m, m + 1, (m + 360) // 2, 360}):
        p = assoc_legendre_pnorm(n, m, nodes)
        assert np.all(np.isfinite(p))
        assert float(np.sum(weights * p * p)) == pytest.approx(expected, rel=1e-9)
    if m < 360:
        p1 = assoc_legendre_pnorm(m, m, nodes)
        p2 = assoc_legendre_pnorm(360, m, nodes)
        assert abs(float(np.sum(weights * p1 * p2))) < 1e-9


@pytest.mark.req("14.2")
def test_no_overflow_nan_or_warning_up_to_degree_and_order_360() -> None:
    xs = np.array([-1.0, -0.999999, -0.5, 0.0, 1e-9, 0.3, 0.9999, 1.0])
    with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
        warnings.simplefilter("error")
        for n in (0, 1, 50, 200, 359, 360):
            ms = np.arange(0, n + 1)
            out = assoc_legendre_pnorm(n, ms[:, None], xs[None, :])
            assert np.all(np.isfinite(out))
            # |P_nm| <= sqrt(2 (2n + 1)) for fully normalized functions.
            assert np.max(np.abs(out)) <= math.sqrt(2.0 * (2 * n + 1)) * (1 + 1e-9)


@pytest.mark.req("14.2")
def test_poles_and_tiny_sine_do_not_underflow_into_nan() -> None:
    # Sectoral terms P_mm underflow double precision near the poles; the values must be
    # zero (or tiny), never NaN, and the m = 0 column must stay exact.
    assert assoc_legendre_pnorm(360, 360, 1.0) == 0.0
    assert assoc_legendre_pnorm(360, 1, -1.0) == 0.0
    assert assoc_legendre_pnorm(360, 0, 1.0) == pytest.approx(math.sqrt(721.0), rel=1e-12)
    assert assoc_legendre_pnorm(360, 0, -1.0) == pytest.approx(math.sqrt(721.0), rel=1e-12)
    assert np.isfinite(assoc_legendre_pnorm(360, 300, 1.0 - 1e-12))


@pytest.mark.req("14.2")
def test_large_order_sectoral_value_is_representable_via_scaling() -> None:
    # Sectoral seeds come from logarithms. Check m = 300 at x = 0 against the closed form.
    m = 300
    x = 0.0
    # Closed form: P_mm(0) = sqrt(2 (2m+1) / (2m)!) (2m-1)!!, with (2m-1)!! = (2m)! / (2^m m!).
    log_closed = (
        0.5 * (math.log(2.0) + math.log(2 * m + 1) - math.lgamma(2 * m + 1))
        + math.lgamma(2 * m + 1)
        - m * math.log(2.0)
        - math.lgamma(m + 1)
    )
    assert assoc_legendre_pnorm(m, m, x) == pytest.approx(math.exp(log_closed), rel=1e-11)


@pytest.mark.req("14.2")
@pytest.mark.parametrize(
    ("args", "msg"),
    [
        ((-1, 0, 0.5), "degree"),
        ((2.5, 0, 0.5), "degree"),
        ((3, 4, 0.5), "order"),
        ((3, -1, 0.5), "order"),
        ((3, 1.5, 0.5), "order"),
        ((3, 1, 1.5), "x"),
        ((3, 1, np.nan), "NaN"),
    ],
)
def test_invalid_input_raises_value_error(args: tuple[Any, ...], msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        assoc_legendre_pnorm(*args)


# --- Requirement 14.3: derivative types -----------------------------------------------------
def _central(f: Callable[[Any], Any], x: float, h: float = 1e-5) -> float:
    return float((f(x + h) - f(x - h)) / (2 * h))


def _central2(f: Callable[[Any], Any], x: float, h: float = 1e-4) -> float:
    return float((f(x + h) - 2 * f(x) + f(x - h)) / (h * h))


SCALAR_FUNCS: list[tuple[str, Callable[[Any], Any], list[float]]] = [
    ("gamma", gamma, [0.3, 1.0, 2.5, 6.7, -1.5]),
    ("gammaln", gammaln, [0.3, 1.0, 2.5, 6.7, -1.5]),
    ("erf", erf, [-2.0, -0.3, 0.0, 0.8, 2.5]),
    ("erfc", erfc, [-2.0, -0.3, 0.0, 0.8, 2.5]),
    ("erfinv", erfinv, [-0.9, -0.3, 0.0, 0.5, 0.95]),
    ("erfcinv", erfcinv, [0.1, 0.7, 1.0, 1.4, 1.9]),
]


@pytest.mark.req("14.3")
@pytest.mark.parametrize(("name", "func", "points"), SCALAR_FUNCS, ids=[s[0] for s in SCALAR_FUNCS])
def test_gradient_and_hessian_match_central_differences(
    name: str, func: Callable[[Any], Any], points: list[float]
) -> None:
    for x0 in points:
        g = func(Gradient(x0, [1.0]))
        h = func(Hessian(x0, [1.0], [[0.0]]))
        assert isinstance(g, Gradient)
        assert isinstance(h, Hessian)
        assert float(g.value) == pytest.approx(float(func(x0)), rel=1e-14)
        assert float(h.value) == pytest.approx(float(func(x0)), rel=1e-14)
        scale = max(1.0, abs(float(func(x0))))
        d1 = _central(func, x0)
        d2 = _central2(func, x0)
        assert float(g.deriv[0]) == pytest.approx(d1, rel=1e-6, abs=1e-8 * scale)
        assert float(h.deriv[0]) == pytest.approx(d1, rel=1e-6, abs=1e-8 * scale)
        assert float(h.second[0, 0]) == pytest.approx(d2, rel=1e-4, abs=1e-5 * scale)


@pytest.mark.req("14.3")
def test_closed_form_first_derivatives() -> None:
    x = 1.7
    g = gamma(Gradient(x, [1.0]))
    assert float(g.deriv[0]) == pytest.approx(float(gamma(x)) * float(sp.digamma(x)), rel=1e-14)
    e = erf(Gradient(x, [1.0]))
    assert float(e.deriv[0]) == pytest.approx(2 / math.sqrt(math.pi) * math.exp(-x * x), rel=1e-14)
    c = erfc(Gradient(x, [1.0]))
    assert float(c.deriv[0]) == pytest.approx(-2 / math.sqrt(math.pi) * math.exp(-x * x), rel=1e-14)


@pytest.mark.req("14.3")
def test_chain_rule_with_two_parameters_and_arrays() -> None:
    a = Hessian(
        np.array([0.5, 1.5]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.zeros((2, 2, 2)),
    )
    out = erf(a * a)
    assert out.shape == (2,)
    # d/da erf(a**2) = 2a * erf'(a**2)
    a0 = np.array([0.5, 1.5])
    expected = 2 * a0 * 2 / math.sqrt(math.pi) * np.exp(-(a0**4))
    np.testing.assert_allclose([out.deriv[0, 0], out.deriv[1, 1]], expected, rtol=1e-13)
    assert out.second.shape == (2, 2, 2)


@pytest.mark.req("14.3")
def test_works_through_laskin_operations() -> None:
    x = Gradient(0.4, [1.0])
    y = lk.exp(erf(x) * gammaln(x + 2.0))
    assert isinstance(y, Gradient)
    assert np.isfinite(y.deriv).all()


@pytest.mark.req("14.3")
@pytest.mark.parametrize("func", [gamma, gammaln])
def test_pole_still_raises_value_error_for_derivative_input(func: Callable[[Any], Any]) -> None:
    with pytest.raises(ValueError, match=r"pole|domain"):
        func(Gradient(-2.0, [1.0]))


@pytest.mark.req("14.3")
def test_derivative_domain_edge_is_not_finite_never_silently_wrong() -> None:
    # erfinv at |y| = 1 is infinite, so the wrapper raises rather than hand back a bad slope.
    with pytest.raises(ValueError):
        erfinv(Gradient(1.0, [1.0]))


@pytest.mark.req("14.3")
def test_plain_input_creates_no_derivative_objects() -> None:
    for func, arg in ((gamma, 2.5), (erf, 0.5), (erfc, 0.5), (gammaln, 2.5), (erfinv, 0.3)):
        assert type(func(arg)) is float
        assert type(func(np.array([arg, arg]))) is np.ndarray
    assert type(assoc_legendre_pnorm(3, 1, 0.5)) is float
    assert type(assoc_legendre_pnorm(3, 1, np.array([0.5]))) is np.ndarray


@pytest.mark.req("14.3")
def test_unsupported_special_function_rejects_derivative_types() -> None:
    with pytest.raises(TypeError, match="bessel_j"):
        bessel_j(0, Gradient(1.0, [1.0]))
    with pytest.raises(TypeError, match="bessel_j"):
        bessel_j(0, Hessian(1.0, [1.0], [[0.0]]))


# Associated Legendre functions -------------------------------------------------------------
PAIRS = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 2), (5, 0), (5, 3), (8, 8), (12, 5), (40, 17)]
LEGENDRES: list[tuple[str, Callable[..., Any]]] = [
    ("pnorm", assoc_legendre_pnorm),
    ("p", assoc_legendre_p),
]


@pytest.mark.req("14.3")
@pytest.mark.parametrize(("name", "func"), LEGENDRES, ids=[s[0] for s in LEGENDRES])
@pytest.mark.parametrize(("n", "m"), PAIRS)
def test_legendre_derivatives_match_central_differences(
    name: str, func: Callable[..., Any], n: int, m: int
) -> None:
    for x0 in (-0.8, -0.2, 0.35, 0.7):
        def f(t: float) -> Any:
            return func(n, m, t)

        g = func(n, m, Gradient(x0, [1.0]))
        h = func(n, m, Hessian(x0, [1.0], [[0.0]]))
        scale = max(1.0, abs(float(f(x0))), abs(_central(f, x0, 1e-5)))
        assert float(g.value) == pytest.approx(float(f(x0)), rel=1e-13, abs=1e-300)
        assert float(g.deriv[0]) == pytest.approx(_central(f, x0, 1e-5), rel=1e-5, abs=1e-6 * scale)
        assert float(h.deriv[0]) == pytest.approx(float(g.deriv[0]), rel=1e-12, abs=1e-300)
        d2 = _central2(f, x0, 1e-4)
        assert float(h.second[0, 0]) == pytest.approx(d2, rel=1e-3, abs=1e-4 * max(scale, abs(d2)))


@pytest.mark.req("14.3")
def test_legendre_order_zero_derivative_is_finite_at_the_poles() -> None:
    # P_n'(1) = n (n + 1) / 2 and P_n''(1) = (n - 1) n (n + 1) (n + 2) / 8.
    n = 6
    h = assoc_legendre_pnorm(n, 0, Hessian(1.0, [1.0], [[0.0]]))
    assert float(h.deriv[0]) == pytest.approx(math.sqrt(2 * n + 1) * n * (n + 1) / 2, rel=1e-12)
    assert float(h.second[0, 0]) == pytest.approx(
        math.sqrt(2 * n + 1) * (n - 1) * n * (n + 1) * (n + 2) / 8, rel=1e-12
    )
    g = assoc_legendre_pnorm(n, 0, Gradient(-1.0, [1.0]))
    assert float(g.deriv[0]) == pytest.approx(
        math.sqrt(2 * n + 1) * (-1) ** (n + 1) * n * (n + 1) / 2, rel=1e-12
    )


@pytest.mark.req("14.3")
def test_legendre_nonzero_order_derivative_at_the_poles_is_not_finite() -> None:
    g = assoc_legendre_pnorm(5, 2, Gradient(1.0, [1.0]))
    assert float(g.value) == 0.0
    assert not np.isfinite(g.deriv).any()


@pytest.mark.req("14.3")
def test_legendre_derivative_with_array_arguments_and_two_parameters() -> None:
    x = Gradient(np.array([0.1, 0.4]), np.array([[1.0, 0.0], [0.0, 1.0]]))
    out = assoc_legendre_pnorm(np.array([[3], [4]]), 2, x)
    assert out.shape == (2, 2)
    assert out.deriv.shape == (2, 2, 2)
    expected = _central(lambda t: assoc_legendre_pnorm(4, 2, t), 0.4)
    assert float(out.deriv[1, 1, 1]) == pytest.approx(expected, rel=1e-6)
    assert float(out.deriv[1, 1, 0]) == 0.0


@pytest.mark.req("14.3")
def test_legendre_degree_or_order_as_derivative_type_raises_type_error() -> None:
    with pytest.raises(TypeError, match="assoc_legendre_pnorm"):
        assoc_legendre_pnorm(Gradient(3.0, [1.0]), 1, 0.5)
    with pytest.raises(TypeError, match="assoc_legendre_p"):
        assoc_legendre_p(3, Gradient(1.0, [1.0]), 0.5)


@pytest.mark.req("14.3")
def test_legendre_derivative_input_outside_domain_raises_value_error() -> None:
    with pytest.raises(ValueError, match="x"):
        assoc_legendre_pnorm(3, 1, Gradient(1.5, [1.0]))
