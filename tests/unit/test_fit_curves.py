"""Unit tests for polynomial and harmonic curve fitting (task 11.3, requirement 7.1)."""

from __future__ import annotations

import numpy as np
import pytest

from laskin.errors import DimensionError, SingularMatrixError
from laskin.fit import FitResult, harmonic_fit, polynomial_fit


@pytest.mark.req("7.1")
def test_polynomial_exact_recovery_and_order() -> None:
    t = np.linspace(-2.0, 3.0, 12)
    y = 1.5 - 2.0 * t + 0.25 * t**3
    res = polynomial_fit(t, y, 3)
    assert isinstance(res, FitResult)
    np.testing.assert_allclose(res.x, [1.5, -2.0, 0.0, 0.25], atol=1e-10)
    assert res.rms < 1e-10
    assert res.covariance.shape == (4, 4)
    assert res.iterations == 1


@pytest.mark.req("7.1")
def test_polynomial_center_scale_is_well_conditioned() -> None:
    t = 1.0e9 + np.linspace(0.0, 100.0, 40)  # seconds, large epoch offset
    s = (t - 1.0e9 - 50.0) / 50.0
    y = 3.0 + 2.0 * s - 1.0 * s**2 + 0.5 * s**3 - 0.2 * s**4 + 0.1 * s**5
    res = polynomial_fit(t, y, 5, center=1.0e9 + 50.0, scale=50.0)
    np.testing.assert_allclose(res.x, [3.0, 2.0, -1.0, 0.5, -0.2, 0.1], atol=1e-9)


@pytest.mark.req("7.1")
def test_polynomial_weights_downweight_outlier() -> None:
    t = np.arange(8.0)
    y = 2.0 + 0.5 * t
    y_bad = y.copy()
    y_bad[3] += 100.0
    w = np.ones(8)
    w[3] = 1e-12
    res = polynomial_fit(t, y_bad, 1, weights=w)
    np.testing.assert_allclose(res.x, [2.0, 0.5], atol=1e-6)
    assert abs(res.residuals[3] - 100.0) < 1e-4  # observed minus computed


@pytest.mark.req("7.1")
def test_polynomial_covariance_matches_formula() -> None:
    t = np.linspace(0.0, 1.0, 10)
    res = polynomial_fit(t, 1.0 + t, 1)
    a = np.column_stack([np.ones(10), t])
    np.testing.assert_allclose(res.covariance, np.linalg.inv(a.T @ a), rtol=1e-9)


@pytest.mark.req("7.1")
def test_polynomial_errors() -> None:
    t = np.arange(5.0)
    with pytest.raises(ValueError):
        polynomial_fit(t, t, -1)
    with pytest.raises(ValueError):
        polynomial_fit(t, t, 1, scale=0.0)
    with pytest.raises(DimensionError):
        polynomial_fit(t, t[:4], 1)
    with pytest.raises(DimensionError):
        polynomial_fit(t.reshape(5, 1), t, 1)
    with pytest.raises(SingularMatrixError):
        polynomial_fit(t[:2], t[:2], 3)  # fewer points than coefficients
    with pytest.raises(ValueError):
        polynomial_fit(np.array([0.0, np.nan, 2.0]), np.arange(3.0), 1)


@pytest.mark.req("7.1")
def test_harmonic_exact_recovery_with_constant() -> None:
    w1, w2 = 2.0 * np.pi / 86400.0, 4.0 * np.pi / 86400.0
    t = np.linspace(0.0, 86400.0, 50)
    y = (
        0.7
        + 1.0 * np.cos(w1 * t)
        - 2.0 * np.sin(w1 * t)
        + 0.3 * np.cos(w2 * t)
        + 0.4 * np.sin(w2 * t)
    )
    res = harmonic_fit(t, y, [w1, w2])
    np.testing.assert_allclose(res.x, [0.7, 1.0, -2.0, 0.3, 0.4], atol=1e-10)
    assert res.rms < 1e-10


@pytest.mark.req("7.1")
def test_harmonic_without_constant() -> None:
    w = 1.3
    t = np.linspace(0.0, 10.0, 30)
    y = 2.0 * np.cos(w * t) + 0.5 * np.sin(w * t)
    res = harmonic_fit(t, y, [w], constant=False)
    np.testing.assert_allclose(res.x, [2.0, 0.5], atol=1e-10)


@pytest.mark.req("7.1")
def test_harmonic_weights_and_noise() -> None:
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 20.0, 200)
    y = 1.0 + np.cos(0.9 * t) + 0.01 * rng.normal(size=200)
    res = harmonic_fit(t, y, [0.9], weights=np.full(200, 1.0e4))
    np.testing.assert_allclose(res.x, [1.0, 1.0, 0.0], atol=0.01)
    assert res.covariance.shape == (3, 3)


@pytest.mark.req("7.1")
def test_harmonic_errors() -> None:
    t = np.linspace(0.0, 10.0, 20)
    with pytest.raises(ValueError):
        harmonic_fit(t, t, [])
    with pytest.raises(ValueError):
        harmonic_fit(t, t, [0.0])
    with pytest.raises(ValueError):
        harmonic_fit(t, t, [-1.0])
    with pytest.raises(ValueError):
        harmonic_fit(t, t, [np.inf])
    with pytest.raises(DimensionError):
        harmonic_fit(t, t[:5], [1.0])
    with pytest.raises(SingularMatrixError):
        harmonic_fit(t, t, [1.0, 1.0])  # duplicate frequency
    with pytest.raises(SingularMatrixError):
        harmonic_fit(t[:3], t[:3], [1.0, 2.0])  # 5 unknowns, 3 points
