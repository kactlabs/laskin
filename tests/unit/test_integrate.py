"""Unit tests for quadrature (task 19.1, Requirement 13)."""
from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from laskin.errors import ConvergenceError
from laskin.integrate import (
    LEBEDEV_ORDERS,
    QuadratureResult,
    adaptive_gauss_kronrod,
    gauss_legendre,
    lebedev_integrate,
    lebedev_rule,
    romberg,
    simpson,
    trapezoid,
)


@pytest.mark.req("13.1")
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 16, 31, 32, 33, 48, 63, 64])
def test_gauss_legendre_exact_for_degree_2n_minus_1(n: int) -> None:
    degree = 2 * n - 1
    # Integral of x**degree + x**(degree // 2) over [0, 1].
    half = degree // 2

    def f(x: float) -> float:
        return x**degree + x**half

    exact = 1.0 / (degree + 1) + 1.0 / (half + 1)
    res = gauss_legendre(f, 0.0, 1.0, n, estimate_error=False)
    assert abs(res.value - exact) / exact < 1e-12
    assert res.evaluations == n


@pytest.mark.req("13.1")
@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=64),
    coeffs=st.lists(st.floats(min_value=0.5, max_value=2.0), min_size=1, max_size=8),
)
def test_gauss_legendre_exact_property(n: int, coeffs: list[float]) -> None:
    """Positive-coefficient polynomials of degree <= 2n - 1 are integrated exactly."""
    degrees = [min(2 * n - 1, k * (2 * n - 1) // len(coeffs)) for k in range(len(coeffs))]

    def f(x: float) -> float:
        return sum(c * x**d for c, d in zip(coeffs, degrees, strict=True))

    exact = sum(c / (d + 1) for c, d in zip(coeffs, degrees, strict=True))
    res = gauss_legendre(f, 0.0, 1.0, n, estimate_error=False)
    assert abs(res.value - exact) / exact < 1e-12


@pytest.mark.req("13.2")
def test_gauss_legendre_returns_error_estimate() -> None:
    res = gauss_legendre(math.exp, 0.0, 1.0, 6)
    assert isinstance(res, QuadratureResult)
    assert abs(res.value - (math.e - 1.0)) < 1e-12
    assert res.error >= abs(res.value - (math.e - 1.0))
    assert res.evaluations == 6 + 3


@pytest.mark.req("13.2")
def test_gauss_legendre_reversed_limits_and_validation() -> None:
    assert gauss_legendre(math.exp, 1.0, 0.0, 6).value == pytest.approx(-(math.e - 1.0))
    with pytest.raises(ValueError):
        gauss_legendre(math.exp, 0.0, 1.0, 0)
    with pytest.raises(ValueError):
        gauss_legendre(math.exp, 0.0, math.inf, 4)
    with pytest.raises(ValueError):
        gauss_legendre(math.exp, 0.0, 1.0, 1)  # an error estimate needs n >= 2


@pytest.mark.req("13.2")
def test_trapezoid_and_simpson_with_error_estimates() -> None:
    exact = 1.0 - math.cos(1.0)
    t = trapezoid(math.sin, 0.0, 1.0, 64)
    s = simpson(math.sin, 0.0, 1.0, 64)
    assert abs(t.value - exact) < 1e-4
    assert abs(s.value - exact) < 1e-9
    assert t.error >= 0.2 * abs(t.value - exact)
    assert s.error >= 0.0
    assert t.evaluations == 2 * 64 + 1
    assert s.evaluations == 2 * 64 + 1


@pytest.mark.req("13.2")
def test_simpson_exact_for_cubic_and_requires_even_n() -> None:
    res = simpson(lambda x: x**3, 0.0, 2.0, 2)
    assert res.value == pytest.approx(4.0, abs=1e-14)
    with pytest.raises(ValueError):
        simpson(math.sin, 0.0, 1.0, 3)
    with pytest.raises(ValueError):
        trapezoid(math.sin, 0.0, 1.0, 0)


@pytest.mark.req("13.2")
def test_non_finite_integrand_is_rejected() -> None:
    with pytest.raises(ValueError):
        trapezoid(lambda x: math.nan, 0.0, 1.0, 4)


@pytest.mark.req("13.2")
def test_romberg_value_and_error() -> None:
    res = romberg(math.exp, 0.0, 1.0, atol=1e-12, rtol=1e-12)
    assert abs(res.value - (math.e - 1.0)) < 1e-11
    assert 0.0 <= res.error <= 1e-11
    assert res.evaluations < 100


@pytest.mark.req("13.3")
def test_romberg_raises_convergence_error_with_best_estimate() -> None:
    def f(x: float) -> float:
        return math.sqrt(x)

    with pytest.raises(ConvergenceError) as info:
        romberg(f, 0.0, 1.0, atol=1e-14, rtol=0.0, max_level=5)
    best = info.value.best_estimate
    assert isinstance(best, QuadratureResult)
    assert abs(best.value - 2.0 / 3.0) < 1e-2
    assert best.error > 1e-14
    assert info.value.partial_result is best
    assert info.value.iterations == 5


@pytest.mark.req("13.2")
def test_adaptive_gauss_kronrod_value_and_error() -> None:
    res = adaptive_gauss_kronrod(lambda x: 1.0 / math.sqrt(x), 0.0, 1.0, atol=1e-8, rtol=1e-8)
    assert abs(res.value - 2.0) < 1e-7
    assert 0.0 < res.error < 1e-6
    assert res.evaluations > 21


@pytest.mark.req("13.2")
def test_adaptive_gauss_kronrod_infinite_interval() -> None:
    res = adaptive_gauss_kronrod(lambda x: math.exp(-x * x), -math.inf, math.inf)
    assert res.value == pytest.approx(math.sqrt(math.pi), rel=1e-8)


@pytest.mark.req("13.3")
def test_adaptive_gauss_kronrod_convergence_error_carries_best_estimate() -> None:
    def f(x: float) -> float:
        return float(abs(x - 0.3) ** -0.9)

    with pytest.raises(ConvergenceError) as info:
        adaptive_gauss_kronrod(f, 0.0, 1.0, atol=1e-14, rtol=1e-14, max_subdivisions=2)
    best = info.value.best_estimate
    assert isinstance(best, QuadratureResult)
    assert math.isfinite(best.value)
    assert best.error > 0.0
    assert info.value.partial_result is best


@pytest.mark.req("13.2")
def test_adaptive_gauss_kronrod_validation() -> None:
    with pytest.raises(ValueError):
        adaptive_gauss_kronrod(math.sin, 0.0, 1.0, atol=0.0, rtol=0.0)
    with pytest.raises(ValueError):
        adaptive_gauss_kronrod(math.sin, 0.0, 1.0, max_subdivisions=0)


def _exp_x(p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.asarray(np.exp(p[0]), dtype=np.float64)


@pytest.mark.req("13.2")
def test_lebedev_rule_weights_sum_to_sphere_area() -> None:
    for order in (3, 5, 17, 29):
        points, weights = lebedev_rule(order)
        assert points.shape[0] == 3
        assert weights.shape == (points.shape[1],)
        assert float(weights.sum()) == pytest.approx(4.0 * math.pi, rel=1e-13)
        assert np.allclose(np.linalg.norm(points, axis=0), 1.0, atol=1e-13)


@pytest.mark.req("13.2")
def test_lebedev_orders_are_all_supported() -> None:
    for order in LEBEDEV_ORDERS:
        points, _ = lebedev_rule(order)
        assert points.shape[0] == 3
    with pytest.raises(ValueError):
        lebedev_rule(4)


@pytest.mark.req("13.2")
def test_lebedev_integrate_with_error_estimate() -> None:
    # Reference from Bellet, Brachet and Croisille (2022): integral of exp(x) over the unit sphere.
    exact = 4.0 * math.pi * math.sinh(1.0)
    res = lebedev_integrate(_exp_x, 29)
    assert abs(res.value - exact) < 1e-12
    assert res.error >= 0.0
    low = lebedev_integrate(_exp_x, 5)
    assert low.error >= abs(low.value - exact)
    with pytest.raises(ValueError):
        lebedev_integrate(_exp_x, 3)  # no lower order to estimate the error from


@pytest.mark.req("13.2")
def test_lebedev_polynomial_exactness() -> None:
    # Integral of x**2 y**2 over the unit sphere is 4 pi / 15 (degree 4, exact for order 7).
    res = lebedev_integrate(lambda p: p[0] ** 2 * p[1] ** 2, 7)
    assert res.value == pytest.approx(4.0 * math.pi / 15.0, rel=1e-13)


@pytest.mark.req("13.2")
def test_lebedev_integrate_rejects_bad_integrand_shape() -> None:
    with pytest.raises(ValueError):
        lebedev_integrate(lambda p: p[0][:-1], 7)
