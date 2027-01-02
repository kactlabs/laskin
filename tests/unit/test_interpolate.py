"""Interpolators of requirement 12: sample reproduction, range checks and Hermite matching."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from laskin.errors import DimensionError
from laskin.interpolate import (
    AkimaInterpolator,
    BicubicInterpolator,
    BilinearInterpolator,
    CubicSplineInterpolator,
    HermiteInterpolator,
    LagrangeInterpolator,
    LinearInterpolator,
    TrilinearInterpolator,
)

X = np.array([0.0, 0.7, 1.1, 2.0, 3.5, 4.0, 5.2])
Y = np.array([1.0, -2.5, 3.0e4, 0.25, -7.0, 1.0e-3, 2.0])
Y2 = np.stack([Y, 1.0 / (1.0 + X)], axis=1)

UNIVARIATE: list[Callable[..., Any]] = [
    LinearInterpolator,
    CubicSplineInterpolator,
    AkimaInterpolator,
    LagrangeInterpolator,
]
IDS = ["linear", "spline", "akima", "lagrange"]


def _rel(a: Any, b: Any) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b) / np.abs(b)))


@pytest.mark.req("12.1")
@pytest.mark.parametrize("cls", UNIVARIATE, ids=IDS)
def test_univariate_returns_samples(cls: Callable[..., Any]) -> None:
    assert _rel(cls(X, Y)(X), Y) <= 1e-12
    assert _rel(cls(X, Y2)(X), Y2) <= 1e-12
    assert cls(X, Y2)(X[3]).shape == (2,)


@pytest.mark.req("12.1")
def test_univariate_interpolates_between_samples() -> None:
    x = np.linspace(0.0, 3.0, 13)
    y = x**2
    assert float(LinearInterpolator(x, y)(0.125)) == pytest.approx(0.03125)
    assert float(CubicSplineInterpolator(x, y)(1.1)) == pytest.approx(1.21, rel=1e-12)
    assert float(AkimaInterpolator(x, y)(1.1)) == pytest.approx(1.21, rel=1e-3)
    assert float(LagrangeInterpolator(x, y)(1.1)) == pytest.approx(1.21, rel=1e-12)


@pytest.mark.req("12.2")
@pytest.mark.parametrize("cls", UNIVARIATE, ids=IDS)
def test_univariate_out_of_range(cls: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="outside"):
        cls(X, Y)(-0.1)
    with pytest.raises(ValueError, match="outside"):
        cls(X, Y)(np.array([1.0, 5.3]))
    with pytest.raises(ValueError):
        cls(X, Y)(np.nan)
    assert np.all(np.isfinite(cls(X, Y, extrapolate=True)(np.array([-0.5, 6.0]))))


@pytest.mark.req("12.2")
def test_linear_extrapolation_continues_end_segment() -> None:
    f = LinearInterpolator([0.0, 1.0, 2.0], [0.0, 1.0, 3.0], extrapolate=True)
    assert float(f(3.0)) == pytest.approx(5.0)
    assert float(f(-1.0)) == pytest.approx(-1.0)


@pytest.mark.parametrize("cls", UNIVARIATE, ids=IDS)
def test_univariate_validation(cls: Callable[..., Any]) -> None:
    with pytest.raises(DimensionError):
        cls(X, Y[:-1])
    with pytest.raises(ValueError, match="increasing"):
        cls(X[::-1], Y)
    with pytest.raises(ValueError, match="finite"):
        cls(X, np.where(Y > 0, Y, np.nan))


def test_results_are_read_only() -> None:
    f = LinearInterpolator(X, Y)
    assert not f.x.flags.writeable
    assert not f.y.flags.writeable
    with pytest.raises(AttributeError):
        f.x = X  # type: ignore[misc]


def _cubic_data(d: int) -> tuple[np.ndarray, np.ndarray]:
    """Samples of sin with derivatives 0..d stacked on axis 1."""
    x = np.array([0.0, 0.4, 1.0, 1.3, 2.5])
    cycle = [np.sin(x), np.cos(x), -np.sin(x), -np.cos(x)]
    values = np.stack([cycle[k % 4] for k in range(d + 1)], axis=1)
    return x, values


@pytest.mark.req("12.3")
@pytest.mark.req("12.1")
@pytest.mark.parametrize("d", [0, 1, 2, 3])
def test_hermite_matches_every_derivative_at_samples(d: int) -> None:
    x, values = _cubic_data(d)
    f = HermiteInterpolator(x, values)
    for k in range(d + 1):
        got = f(x, derivative=k)
        assert np.max(np.abs(got - values[:, k])) <= 1e-12 * np.max(np.abs(values[:, k]))
    assert f(x).shape == x.shape


@pytest.mark.req("12.3")
def test_hermite_position_velocity_vector_state() -> None:
    x = np.array([0.0, 1.0, 2.5, 4.0])
    pos = np.stack([x**3, np.cos(x), 1e6 + x], axis=1)
    vel = np.stack([3 * x**2, -np.sin(x), np.ones_like(x)], axis=1)
    f = HermiteInterpolator(x, np.stack([pos, vel], axis=1))
    assert f(x).shape == (4, 3)
    assert np.allclose(f(x), pos, rtol=1e-12, atol=0.0)
    assert np.allclose(f(x, derivative=1), vel, rtol=1e-12, atol=1e-15)
    assert f(1.7).shape == (3,)


@pytest.mark.req("12.1")
def test_hermite_reproduces_polynomial_of_matching_degree() -> None:
    poly = np.polynomial.Polynomial([1.0, -2.0, 0.5, 3.0])  # degree 3 -> position+velocity
    x = np.array([0.0, 0.9, 2.0])
    d1 = poly.deriv()
    f = HermiteInterpolator(x, np.stack([poly(x), d1(x)], axis=1))
    t = np.array([0.3, 1.4, 1.95])
    assert np.allclose(f(t), poly(t), rtol=1e-12)
    assert np.allclose(f(t, derivative=1), d1(t), rtol=1e-12)
    assert np.allclose(f(t, derivative=2), d1.deriv()(t), rtol=1e-11)


@pytest.mark.req("12.2")
def test_hermite_out_of_range_and_validation() -> None:
    x, values = _cubic_data(1)
    with pytest.raises(ValueError, match="outside"):
        HermiteInterpolator(x, values)(3.0)
    assert np.isfinite(HermiteInterpolator(x, values, extrapolate=True)(3.0))
    with pytest.raises(DimensionError):
        HermiteInterpolator(x, values[:-1])
    with pytest.raises(ValueError, match="increasing"):
        HermiteInterpolator(x[::-1], values)


GX = np.array([0.0, 0.5, 1.5, 2.0, 3.0])
GY = np.array([-1.0, 0.0, 0.8, 1.7, 2.0, 2.5])
GZ = np.array([1.0, 2.0, 2.5, 4.0])
F2 = 2.0 + np.sin(GX)[:, None] * np.cos(GY)[None, :] + GX[:, None] * 1e-3
F3 = 3.0 + GX[:, None, None] * GY[None, :, None] + GZ[None, None, :] ** 2


@pytest.mark.req("12.1")
@pytest.mark.parametrize("cls", [BilinearInterpolator, BicubicInterpolator])
def test_grid_2d_returns_samples(cls: Callable[..., Any]) -> None:
    f = cls(GX, GY, F2)
    xx, yy = np.meshgrid(GX, GY, indexing="ij")
    assert _rel(f(xx, yy), F2) <= 1e-12
    assert float(f(GX[2], GY[3])) == F2[2, 3]


@pytest.mark.req("12.1")
def test_trilinear_returns_samples() -> None:
    f = TrilinearInterpolator(GX, GY, GZ, F3)
    xx, yy, zz = np.meshgrid(GX, GY, GZ, indexing="ij")
    assert _rel(f(xx, yy, zz), F3) <= 1e-12


@pytest.mark.req("12.1")
def test_grid_linear_is_exact_for_multilinear_functions() -> None:
    f2 = BilinearInterpolator(
        GX, GY, 1.0 + 2 * GX[:, None] - GY[None, :] + GX[:, None] * GY[None, :]
    )
    assert float(f2(0.9, 1.1)) == pytest.approx(1.0 + 1.8 - 1.1 + 0.99, rel=1e-12)
    f3 = TrilinearInterpolator(
        GX, GY, GZ, GX[:, None, None] * GY[None, :, None] * GZ[None, None, :]
    )
    assert float(f3(0.9, 1.1, 3.0)) == pytest.approx(0.9 * 1.1 * 3.0, rel=1e-12)


@pytest.mark.req("12.1")
def test_bicubic_is_more_accurate_than_bilinear_on_smooth_data() -> None:
    x = np.linspace(0.0, 2.0, 9)
    v = np.sin(x)[:, None] * np.cos(x)[None, :]
    exact = np.sin(0.83) * np.cos(1.27)
    err_lin = abs(float(BilinearInterpolator(x, x, v)(0.83, 1.27)) - exact)
    err_cub = abs(float(BicubicInterpolator(x, x, v)(0.83, 1.27)) - exact)
    assert err_cub < err_lin / 10


@pytest.mark.req("12.2")
def test_grid_out_of_range() -> None:
    for f, args in (
        (BilinearInterpolator(GX, GY, F2), (3.1, 0.0)),
        (BicubicInterpolator(GX, GY, F2), (1.0, -1.1)),
        (TrilinearInterpolator(GX, GY, GZ, F3), (1.0, 1.0, 4.5)),
    ):
        with pytest.raises(ValueError, match="outside"):
            f(*args)
    assert np.isfinite(BilinearInterpolator(GX, GY, F2, extrapolate=True)(3.1, 0.0))
    assert np.isfinite(BicubicInterpolator(GX, GY, F2, extrapolate=True)(3.1, 0.0))
    assert np.isfinite(TrilinearInterpolator(GX, GY, GZ, F3, extrapolate=True)(1.0, 1.0, 4.5))


def test_grid_validation() -> None:
    with pytest.raises(DimensionError):
        BilinearInterpolator(GX, GY, F2.T)
    with pytest.raises(DimensionError):
        TrilinearInterpolator(GX, GY, GZ, F2)
    with pytest.raises(ValueError, match="increasing"):
        BilinearInterpolator(GX[::-1], GY, F2)
    with pytest.raises(ValueError, match="at least 4"):
        BicubicInterpolator(GX[:3], GY, F2[:3])


def test_grid_broadcasts_coordinates() -> None:
    f = BilinearInterpolator(GX, GY, F2)
    assert f(np.array([[0.2], [1.0]]), np.array([0.0, 1.0, 2.0])).shape == (2, 3)
