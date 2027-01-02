"""Unit tests for correlated Gaussian vectors and Gauss-Markov processes (task 12.3)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from laskin import stats
from laskin.errors import DimensionError, SingularMatrixError

# Reference test covariance: units of m^2, strongly correlated, positive definite.
REF_MEAN = np.array([1.0, -2.0, 0.5])
REF_COV = np.array(
    [
        [4.0, 1.2, -0.8],
        [1.2, 2.25, 0.6],
        [-0.8, 0.6, 1.0],
    ]
)


@pytest.mark.req("9.1", "17.3")
def test_same_seed_same_sequence() -> None:
    a = stats.correlated_gaussian(np.random.default_rng(42), REF_MEAN, REF_COV, size=50)
    b = stats.correlated_gaussian(np.random.default_rng(42), REF_MEAN, REF_COV, size=50)
    c = stats.correlated_gaussian(np.random.default_rng(43), REF_MEAN, REF_COV, size=50)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    p = stats.gauss_markov(np.random.default_rng(1), np.arange(20.0), tau=5.0, sigma=2.0)
    q = stats.gauss_markov(np.random.default_rng(1), np.arange(20.0), tau=5.0, sigma=2.0)
    np.testing.assert_array_equal(p.values, q.values)


@pytest.mark.req("17.3")
def test_no_global_state_used() -> None:
    np.random.seed(0)
    before = np.random.get_state()[1].copy()  # type: ignore[index]
    stats.correlated_gaussian(np.random.default_rng(0), REF_MEAN, REF_COV, size=10)
    stats.gauss_markov(np.random.default_rng(0), np.arange(5.0), tau=1.0, sigma=1.0)
    after = np.random.get_state()[1]  # type: ignore[index]
    np.testing.assert_array_equal(before, after)


@pytest.mark.req("9.1", "17.3")
def test_rng_is_required_generator() -> None:
    with pytest.raises(TypeError):
        stats.correlated_gaussian(42, REF_MEAN, REF_COV)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        stats.gauss_markov(np.random, np.arange(3.0), tau=1.0, sigma=1.0)  # type: ignore[arg-type]


@pytest.mark.req("9.3")
def test_million_samples_reproduce_covariance_within_5_standard_errors() -> None:
    n = 1_000_000
    x = stats.correlated_gaussian(np.random.default_rng(2024), REF_MEAN, REF_COV, size=n)
    assert x.shape == (n, 3)
    emp = np.cov(x, rowvar=False)
    # Gaussian: Var(S_ij) = (C_ij^2 + C_ii C_jj) / (n - 1).
    diag = np.diag(REF_COV)
    se = np.sqrt((REF_COV**2 + np.outer(diag, diag)) / (n - 1))
    assert np.all(np.abs(emp - REF_COV) <= 5.0 * se)
    mean_se = np.sqrt(diag / n)
    assert np.all(np.abs(x.mean(axis=0) - REF_MEAN) <= 5.0 * mean_se)


@pytest.mark.req("9.3")
def test_singular_psd_covariance_is_sampled_on_its_subspace() -> None:
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    x = stats.correlated_gaussian(np.random.default_rng(3), [0.0, 0.0], cov, size=1000)
    np.testing.assert_allclose(x[:, 0], x[:, 1], atol=1e-12)
    assert x[:, 0].std() > 0.5


@pytest.mark.req("9.3")
def test_non_psd_covariance_raises() -> None:
    with pytest.raises(SingularMatrixError):
        stats.correlated_gaussian(np.random.default_rng(0), [0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])


@pytest.mark.req("9.3")
def test_invalid_inputs() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(DimensionError):
        stats.correlated_gaussian(rng, [0.0, 0.0], np.eye(3))
    with pytest.raises(DimensionError):
        stats.correlated_gaussian(rng, [0.0, 0.0, 0.0], np.ones((2, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        stats.correlated_gaussian(rng, [0.0, 0.0], [[1.0, 0.5], [0.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        stats.correlated_gaussian(rng, [0.0, 0.0], [[1.0, np.nan], [np.nan, 1.0]])
    with pytest.raises(ValueError, match="size"):
        stats.correlated_gaussian(rng, [0.0, 0.0], np.eye(2), size=-1)


@pytest.mark.req("9.1")
def test_gauss_markov_stationary_statistics() -> None:
    tau, sigma, dt = 3.0, 2.0, 0.5
    times = dt * np.arange(400_000)
    path = stats.gauss_markov(np.random.default_rng(5), times, tau=tau, sigma=sigma, mean=1.5)
    v = path.values
    assert v.shape == times.shape
    assert abs(v.mean() - 1.5) < 0.1
    assert abs(v.std() - sigma) < 0.05
    phi = np.exp(-dt / tau)
    lag1 = np.corrcoef(v[:-1], v[1:])[0, 1]
    assert abs(lag1 - phi) < 0.01


@pytest.mark.req("9.1")
def test_gauss_markov_exact_for_nonuniform_steps_and_fixed_start() -> None:
    times = np.array([0.0, 0.1, 5.0, 5.2, 50.0])
    rng_args = (0.7, 0.3)
    paths = np.array(
        [
            stats.gauss_markov(
                np.random.default_rng(s), times, tau=rng_args[0], sigma=rng_args[1], x0=2.0
            ).values
            for s in range(20_000)
        ]
    )
    assert np.all(paths[:, 0] == 2.0)
    # Conditional mean decays as exp(-dt/tau) and variance is sigma^2 (1 - phi^2).
    phi = np.exp(-0.1 / 0.7)
    assert abs(paths[:, 1].mean() - 2.0 * phi) < 5 * 0.3 / np.sqrt(20_000)
    np.testing.assert_allclose(paths[:, 1].var(), 0.09 * (1 - phi**2), rtol=0.05)
    # After a long gap the state has forgotten x0.
    assert abs(paths[:, 4].mean()) < 5 * 0.3 / np.sqrt(20_000)
    np.testing.assert_allclose(paths[:, 4].std(), 0.3, rtol=0.03)


@pytest.mark.req("17.3")
def test_gauss_markov_result_is_frozen() -> None:
    path = stats.gauss_markov(np.random.default_rng(0), np.arange(4.0), tau=1.0, sigma=1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        path.values = np.zeros(4)  # type: ignore[misc]
    with pytest.raises(ValueError):
        path.values[0] = 1.0
    with pytest.raises(ValueError):
        path.times[0] = 1.0


@pytest.mark.req("9.1")
def test_gauss_markov_invalid_inputs() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(3.0)
    with pytest.raises(ValueError, match="tau"):
        stats.gauss_markov(rng, t, tau=0.0, sigma=1.0)
    with pytest.raises(ValueError, match="sigma"):
        stats.gauss_markov(rng, t, tau=1.0, sigma=-1.0)
    with pytest.raises(ValueError, match="increasing"):
        stats.gauss_markov(rng, [0.0, 2.0, 1.0], tau=1.0, sigma=1.0)
    with pytest.raises(DimensionError):
        stats.gauss_markov(rng, np.zeros((2, 2)), tau=1.0, sigma=1.0)
