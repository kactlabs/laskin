"""Property 12: interpolation passes through its samples.

**Property 12: Interpolation passes through its samples.**
**Validates: Requirements 12.1, 12.3**

For random valid samples, every interpolator returns the sample value at every sample
point, compared for exact equality (no tolerance). Hermite interpolation also returns the
stored derivative of every order at every sample, so position, velocity and higher
derivatives all match.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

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

Array = NDArray[np.float64]

_SETTINGS = settings(max_examples=200, deadline=None)
_VALUE = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)


# ----------------------------------------------------------------- strategies
@st.composite
def _axis(draw: st.DrawFn, min_size: int, max_size: int) -> Array:
    """Strictly increasing axis with gaps of at least 0.1."""
    n = draw(st.integers(min_size, max_size))
    start = draw(st.floats(-100.0, 100.0, allow_nan=False, allow_infinity=False))
    gaps = draw(st.lists(st.floats(0.1, 10.0), min_size=n - 1, max_size=n - 1))
    return np.concatenate(([start], start + np.cumsum(gaps)))


@st.composite
def _array(draw: st.DrawFn, shape: tuple[int, ...]) -> Array:
    size = int(np.prod(shape))
    flat = draw(st.lists(_VALUE, min_size=size, max_size=size))
    return np.array(flat, dtype=np.float64).reshape(shape)


@st.composite
def _samples(draw: st.DrawFn, min_size: int, max_size: int) -> tuple[Array, Array]:
    """Axis and values of shape ``(n,)`` or ``(n, m)``."""
    x = draw(_axis(min_size, max_size))
    tail = draw(st.sampled_from([(), (1,), (3,)]))
    return x, draw(_array((x.size, *tail)))


# --------------------------------------------------------------- one-dimensional
_UNIVARIATE: list[tuple[type[Any], int, int]] = [
    (LinearInterpolator, 2, 12),
    (CubicSplineInterpolator, 4, 12),
    (AkimaInterpolator, 2, 12),
    (LagrangeInterpolator, 2, 8),
]


@pytest.mark.req("12.1")
@pytest.mark.req("12.3")
@pytest.mark.parametrize(
    ("cls", "lo", "hi"), _UNIVARIATE, ids=[c.__name__ for c, _, _ in _UNIVARIATE]
)
@_SETTINGS
@given(data=st.data())
def test_property12_univariate_returns_samples(
    cls: Callable[..., Any], lo: int, hi: int, data: st.DataObject
) -> None:
    x, y = data.draw(_samples(lo, hi))
    f = cls(x, y)
    out = f(x)
    assert out.shape == y.shape
    np.testing.assert_array_equal(out, y)
    for i in range(x.size):  # scalar evaluation at each sample
        np.testing.assert_array_equal(f(float(x[i])), y[i])


@pytest.mark.req("12.1")
@pytest.mark.req("12.3")
@_SETTINGS
@given(
    x=_axis(2, 10),
    d=st.integers(0, 3),
    m=st.sampled_from([None, 1, 3]),
    data=st.data(),
)
def test_property12_hermite_matches_every_stored_derivative(
    x: Array, d: int, m: int | None, data: st.DataObject
) -> None:
    shape = (x.size, d + 1) if m is None else (x.size, d + 1, m)
    values = data.draw(_array(shape))
    f = HermiteInterpolator(x, values)
    for k in range(d + 1):  # position, velocity, acceleration, jerk
        np.testing.assert_array_equal(f(x, derivative=k), values[:, k])
        np.testing.assert_array_equal(f(float(x[-1]), derivative=k), values[-1, k])


# ----------------------------------------------------------------------- grids
@pytest.mark.req("12.1")
@pytest.mark.req("12.3")
@pytest.mark.parametrize("cls", [BilinearInterpolator, BicubicInterpolator])
@_SETTINGS
@given(data=st.data())
def test_property12_2d_grids_return_nodes(cls: Callable[..., Any], data: st.DataObject) -> None:
    lo = 4 if cls is BicubicInterpolator else 2
    x = data.draw(_axis(lo, 6))
    y = data.draw(_axis(lo, 6))
    v = data.draw(_array((x.size, y.size)))
    f = cls(x, y, v)
    gx, gy = np.meshgrid(x, y, indexing="ij")
    np.testing.assert_array_equal(f(gx, gy), v)


@pytest.mark.req("12.1")
@pytest.mark.req("12.3")
@_SETTINGS
@given(data=st.data())
def test_property12_trilinear_returns_nodes(data: st.DataObject) -> None:
    x = data.draw(_axis(2, 5))
    y = data.draw(_axis(2, 5))
    z = data.draw(_axis(2, 5))
    v = data.draw(_array((x.size, y.size, z.size)))
    f = TrilinearInterpolator(x, y, z, v)
    gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
    np.testing.assert_array_equal(f(gx, gy, gz), v)
