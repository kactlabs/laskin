"""Unit tests for open root finding and polynomial roots (task 4.2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from laskin.diff import Gradient
from laskin.errors import ConvergenceError
from laskin.roots import RootResult, newton, polynomial_roots, secant

SQRT2 = math.sqrt(2.0)


def _sq(x: float) -> float:
    return x * x - 2.0


def _dsq(x: float) -> float:
    return 2.0 * x


@pytest.mark.req("6.1")
def test_secant_converges() -> None:
    res = secant(_sq, 1.0, 2.0)
    assert isinstance(res, RootResult)
    assert abs(res.x - SQRT2) < 1e-11
    assert abs(res.f) < 1e-10
    assert res.bracket is None
    assert res.evaluations >= 2


@pytest.mark.req("6.1")
def test_secant_exact_root_at_start() -> None:
    res = secant(lambda x: x - 1.0, 1.0, 3.0)
    assert res.x == 1.0
    assert res.f == 0.0


@pytest.mark.req("6.1")
def test_secant_flat_function_raises() -> None:
    with pytest.raises(ConvergenceError) as info:
        secant(lambda x: 1.0, 0.0, 1.0)
    assert isinstance(info.value.best_estimate, RootResult)


@pytest.mark.req("6.1")
def test_secant_max_iter_raises_with_best_estimate() -> None:
    with pytest.raises(ConvergenceError) as info:
        secant(_sq, 1.0, 2.0, max_iter=2)
    assert info.value.iterations == 2
    assert isinstance(info.value.best_estimate, RootResult)


@pytest.mark.req("6.1")
def test_newton_with_explicit_derivative() -> None:
    res = newton(_sq, 1.0, df=_dsq)
    assert abs(res.x - SQRT2) < 1e-12
    assert res.bracket is None
    assert res.iterations < 10


@pytest.mark.req("6.4")
def test_newton_without_derivative_uses_autodiff() -> None:
    calls: list[type] = []

    def f(x: Any) -> Any:
        calls.append(type(x))
        return x * x - 2.0

    res = newton(f, 1.0)
    assert abs(res.x - SQRT2) < 1e-12
    assert any(c is Gradient for c in calls)
    assert res.evaluations >= res.iterations


@pytest.mark.req("6.4")
def test_newton_autodiff_matches_explicit_derivative() -> None:
    auto = newton(lambda x: x * x * x - 5.0, 2.0)
    explicit = newton(lambda x: x**3 - 5.0, 2.0, df=lambda x: 3.0 * x * x)
    assert abs(auto.x - explicit.x) < 1e-12


@pytest.mark.req("6.4")
def test_newton_autodiff_with_elementary_function() -> None:
    res = newton(lambda x: np.cos(x) - x, 1.0)
    assert abs(res.x - 0.7390851332151607) < 1e-12


@pytest.mark.req("6.1")
def test_newton_zero_derivative_raises() -> None:
    with pytest.raises(ConvergenceError):
        newton(_sq, 0.0, df=_dsq)


@pytest.mark.req("6.1")
def test_newton_max_iter_raises() -> None:
    with pytest.raises(ConvergenceError) as info:
        newton(lambda x: math.atan(x), 2.0, df=lambda x: 1.0 / (1.0 + x * x), max_iter=5)
    assert info.value.iterations == 5


@pytest.mark.req("6.1")
def test_open_methods_validate_arguments() -> None:
    with pytest.raises(ValueError):
        newton(_sq, 1.0, df=_dsq, xtol=0.0)
    with pytest.raises(ValueError):
        secant(_sq, 1.0, 2.0, max_iter=0)
    with pytest.raises(ValueError):
        secant(_sq, math.nan, 2.0)


@pytest.mark.req("6.1")
def test_polynomial_roots_real_and_complex() -> None:
    roots = polynomial_roots([1.0, 0.0, -3.0, 2.0])  # (x - 1)^2 (x + 2)
    assert roots.shape == (3,)
    assert np.allclose(sorted(roots.real), [-2.0, 1.0, 1.0], atol=1e-7)
    roots = polynomial_roots([1.0, 0.0, 1.0])
    assert np.allclose(sorted(roots.imag), [-1.0, 1.0])
    assert np.allclose(roots.real, 0.0)


@pytest.mark.req("6.1")
def test_polynomial_roots_leading_and_trailing_zeros() -> None:
    roots = polynomial_roots([0.0, 1.0, -3.0, 2.0, 0.0])  # x (x - 1)(x - 2)
    assert np.allclose(sorted(roots.real), [0.0, 1.0, 2.0])


@pytest.mark.req("6.1")
def test_polynomial_roots_constant_and_invalid() -> None:
    assert polynomial_roots([5.0]).size == 0
    with pytest.raises(ValueError):
        polynomial_roots([0.0, 0.0])
    with pytest.raises(ValueError):
        polynomial_roots([])
    with pytest.raises(ValueError):
        polynomial_roots([1.0, math.nan])
    with pytest.raises(ValueError):
        polynomial_roots([[1.0, 2.0]])
