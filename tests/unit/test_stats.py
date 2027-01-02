"""Unit tests for ``laskin.stats`` wrappers (task 12.1, requirement 9.1)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from scipy import stats as sps

from laskin import stats
from laskin.errors import DimensionError, LaskinError

RNG_DATA = np.random.default_rng(12345)
X = RNG_DATA.normal(2.0, 3.0, 200)
Y = RNG_DATA.normal(2.5, 2.0, 150)


@pytest.mark.req("9.1")
def test_describe_matches_scipy() -> None:
    d = stats.describe(X)
    assert d.n == 200
    np.testing.assert_allclose(d.mean, np.mean(X))
    np.testing.assert_allclose(d.variance, np.var(X, ddof=1))
    np.testing.assert_allclose(d.std, np.std(X, ddof=1))
    np.testing.assert_allclose(d.skewness, sps.skew(X))
    np.testing.assert_allclose(d.kurtosis, sps.kurtosis(X))
    assert d.minimum == X.min()
    assert d.maximum == X.max()


@pytest.mark.req("9.1")
def test_results_are_frozen_and_slotted() -> None:
    d = stats.describe(X)
    assert dataclasses.is_dataclass(d)
    assert not hasattr(d, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.mean = 0.0  # type: ignore[misc]


@pytest.mark.req("9.1")
def test_describe_errors() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        stats.describe([1.0])
    with pytest.raises(ValueError, match="finite"):
        stats.describe([1.0, np.nan, 2.0])
    with pytest.raises(DimensionError):
        stats.describe(np.ones((3, 3)))


@pytest.mark.req("9.1")
def test_covariance_and_correlation() -> None:
    data = np.column_stack([X[:150], Y, X[:150] + Y])
    np.testing.assert_allclose(stats.covariance(data), np.cov(data, rowvar=False))
    np.testing.assert_allclose(stats.correlation(data), np.corrcoef(data, rowvar=False))
    corr = stats.correlation(data)
    np.testing.assert_allclose(np.diag(corr), 1.0)


@pytest.mark.req("9.1")
def test_covariance_errors() -> None:
    with pytest.raises(DimensionError):
        stats.covariance(np.ones(5))
    with pytest.raises(ValueError, match="at least 2"):
        stats.covariance(np.ones((1, 3)))
    with pytest.raises(ValueError, match="zero variance"):
        stats.correlation(np.column_stack([np.ones(5), np.arange(5.0)]))


@pytest.mark.req("9.1")
def test_linear_regression_recovers_line() -> None:
    t = np.linspace(0.0, 10.0, 50)
    noise = np.random.default_rng(1).normal(0.0, 0.1, 50)
    r = stats.linear_regression(t, 3.0 - 0.5 * t + noise)
    ref = sps.linregress(t, 3.0 - 0.5 * t + noise)
    np.testing.assert_allclose(r.slope, ref.slope)
    np.testing.assert_allclose(r.intercept, ref.intercept)
    np.testing.assert_allclose(r.rvalue, ref.rvalue)
    np.testing.assert_allclose(r.pvalue, ref.pvalue)
    np.testing.assert_allclose(r.slope_stderr, ref.stderr)
    np.testing.assert_allclose(r.intercept_stderr, ref.intercept_stderr)
    assert abs(r.slope + 0.5) < 0.01


@pytest.mark.req("9.1")
def test_linear_regression_errors() -> None:
    with pytest.raises(DimensionError):
        stats.linear_regression([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="at least 3"):
        stats.linear_regression([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="identical"):
        stats.linear_regression([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])


@pytest.mark.req("9.1")
@pytest.mark.parametrize(
    ("dist", "ref"),
    [
        (stats.normal(1.0, 2.0), sps.norm(1.0, 2.0)),
        (stats.uniform(-1.0, 3.0), sps.uniform(-1.0, 4.0)),
        (stats.exponential(2.0), sps.expon(scale=2.0)),
        (stats.lognormal(0.1, 0.5), sps.lognorm(0.5, scale=np.exp(0.1))),
        (stats.gamma(2.5, 1.5), sps.gamma(2.5, scale=1.5)),
        (stats.beta(2.0, 3.0), sps.beta(2.0, 3.0)),
        (stats.student_t(5.0), sps.t(5.0)),
        (stats.chi_squared(4.0), sps.chi2(4.0)),
        (stats.f_distribution(3.0, 7.0), sps.f(3.0, 7.0)),
    ],
)
def test_distributions_match_scipy(dist: stats.Distribution, ref: Any) -> None:
    x = np.array([0.2, 0.5, 0.9])
    q = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(dist.pdf(x), ref.pdf(x))
    np.testing.assert_allclose(dist.cdf(x), ref.cdf(x))
    np.testing.assert_allclose(dist.sf(x), ref.sf(x))
    np.testing.assert_allclose(dist.ppf(q), ref.ppf(q))
    np.testing.assert_allclose(dist.mean, ref.mean())
    np.testing.assert_allclose(dist.variance, ref.var())
    np.testing.assert_allclose(dist.cdf(dist.ppf(q)), q)


@pytest.mark.req("9.1")
def test_distribution_sampling_is_seeded() -> None:
    d = stats.normal(0.0, 1.0)
    a = d.rvs(np.random.default_rng(7), 5)
    b = d.rvs(np.random.default_rng(7), 5)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5,)
    assert d.rvs(np.random.default_rng(7), (2, 3)).shape == (2, 3)
    with pytest.raises(TypeError, match="Generator"):
        d.rvs(42, 3)  # type: ignore[arg-type]


@pytest.mark.req("9.1")
@pytest.mark.parametrize(
    "make",
    [
        lambda: stats.normal(0.0, 0.0),
        lambda: stats.uniform(1.0, 1.0),
        lambda: stats.exponential(-1.0),
        lambda: stats.lognormal(0.0, -1.0),
        lambda: stats.gamma(0.0, 1.0),
        lambda: stats.beta(1.0, 0.0),
        lambda: stats.student_t(0.0),
        lambda: stats.chi_squared(-2.0),
        lambda: stats.f_distribution(1.0, 0.0),
        lambda: stats.normal(float("nan"), 1.0),
    ],
)
def test_distribution_parameter_errors(make: object) -> None:
    with pytest.raises(ValueError, match=r"positive|finite|greater"):
        make()  # type: ignore[operator]


@pytest.mark.req("9.1")
def test_t_tests_match_scipy() -> None:
    one = stats.t_test(X, popmean=1.0)
    ref = sps.ttest_1samp(X, 1.0)
    np.testing.assert_allclose(one.statistic, ref.statistic)
    np.testing.assert_allclose(one.pvalue, ref.pvalue)
    assert one.df == 199.0

    welch = stats.t_test(X, Y)
    refw = sps.ttest_ind(X, Y, equal_var=False)
    np.testing.assert_allclose(welch.statistic, refw.statistic)
    np.testing.assert_allclose(welch.pvalue, refw.pvalue)
    assert welch.df is not None
    np.testing.assert_allclose(welch.df, refw.df)

    pooled = stats.t_test(X, Y, equal_var=True)
    np.testing.assert_allclose(pooled.pvalue, sps.ttest_ind(X, Y).pvalue)
    assert pooled.df == 348.0

    paired = stats.t_test(X[:150], Y, paired=True)
    np.testing.assert_allclose(paired.pvalue, sps.ttest_rel(X[:150], Y).pvalue)


@pytest.mark.req("9.1")
def test_t_test_errors() -> None:
    with pytest.raises(ValueError, match="popmean"):
        stats.t_test(X, Y, popmean=1.0)
    with pytest.raises(DimensionError):
        stats.t_test(X, Y, paired=True)
    with pytest.raises(ValueError, match="at least 2"):
        stats.t_test([1.0])


@pytest.mark.req("9.1")
def test_chi_squared_test() -> None:
    obs = np.array([18.0, 22.0, 20.0, 40.0])
    r = stats.chi_squared_test(obs, [25.0, 25.0, 25.0, 25.0])
    ref = sps.chisquare(obs, [25.0] * 4)
    np.testing.assert_allclose(r.statistic, ref.statistic)
    np.testing.assert_allclose(r.pvalue, ref.pvalue)
    assert r.df == 3.0
    uniform = stats.chi_squared_test(obs)
    np.testing.assert_allclose(uniform.pvalue, sps.chisquare(obs).pvalue)
    assert stats.chi_squared_test(obs, ddof=1).df == 2.0
    with pytest.raises(DimensionError):
        stats.chi_squared_test(obs, [1.0, 2.0])
    with pytest.raises(ValueError, match="negative"):
        stats.chi_squared_test([-1.0, 2.0])


@pytest.mark.req("9.1")
def test_f_test() -> None:
    r = stats.f_test(X, Y)
    f = np.var(X, ddof=1) / np.var(Y, ddof=1)
    np.testing.assert_allclose(r.statistic, f)
    p = 2.0 * min(sps.f.cdf(f, 199, 149), sps.f.sf(f, 199, 149))
    np.testing.assert_allclose(r.pvalue, p)
    assert r.df == 199.0
    assert r.df2 == 149.0
    with pytest.raises(ValueError, match="zero variance"):
        stats.f_test(np.ones(5), Y)


@pytest.mark.req("9.1")
def test_ks_tests() -> None:
    z = np.random.default_rng(3).normal(0.0, 1.0, 300)
    one = stats.ks_test(z, stats.normal(0.0, 1.0))
    ref = sps.kstest(z, "norm")
    np.testing.assert_allclose(one.statistic, ref.statistic)
    np.testing.assert_allclose(one.pvalue, ref.pvalue)
    assert one.pvalue > 0.01
    bad = stats.ks_test(z, stats.normal(1.0, 1.0))
    assert bad.pvalue < 1e-6
    two = stats.ks_test(X, Y)
    reft = sps.ks_2samp(X, Y)
    np.testing.assert_allclose(two.statistic, reft.statistic)
    np.testing.assert_allclose(two.pvalue, reft.pvalue)
    with pytest.raises(TypeError, match="Distribution"):
        stats.ks_test(X, "norm")


@pytest.mark.req("9.1")
def test_wilcoxon_test() -> None:
    d = X[:150] - Y
    r = stats.wilcoxon_test(d)
    ref = sps.wilcoxon(d)
    np.testing.assert_allclose(r.statistic, ref.statistic)
    np.testing.assert_allclose(r.pvalue, ref.pvalue)
    paired = stats.wilcoxon_test(X[:150], Y)
    np.testing.assert_allclose(paired.pvalue, ref.pvalue)
    with pytest.raises(DimensionError):
        stats.wilcoxon_test(X, Y)
    with pytest.raises(ValueError, match="all zero"):
        stats.wilcoxon_test(np.zeros(5))


@pytest.mark.req("9.1")
def test_errors_are_laskin_errors() -> None:
    with pytest.raises(LaskinError):
        stats.t_test(X, Y, paired=True)
