"""Hypothesis tests: t, chi-squared, F, Kolmogorov-Smirnov and Wilcoxon.

All p-values are two-sided. Statistics are dimensionless except where noted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sps

from laskin.errors import DimensionError
from laskin.stats._common import as_float, same_shape, sample_1d
from laskin.stats._distributions import Distribution

__all__ = [
    "TestResult",
    "chi_squared_test",
    "f_test",
    "ks_test",
    "t_test",
    "wilcoxon_test",
]


@dataclass(frozen=True, slots=True)
class TestResult:
    """Outcome of a hypothesis test.

    Attributes:
        statistic: Test statistic, dimensionless.
        pvalue: Two-sided p-value, in ``[0, 1]``.
        df: Degrees of freedom (numerator for the F test), or ``None`` when the test
            has none.
        df2: Denominator degrees of freedom for the F test, otherwise ``None``.
    """

    __test__ = False  # not a pytest test class

    statistic: float
    pvalue: float
    df: float | None = None
    df2: float | None = None


def t_test(
    x: ArrayLike,
    y: ArrayLike | None = None,
    *,
    popmean: float | None = None,
    paired: bool = False,
    equal_var: bool = False,
) -> TestResult:
    """Student t test for one sample, two samples or paired samples.

    With only ``x``, the mean is compared with ``popmean`` (default 0). With ``y``
    the means of two independent samples are compared (Welch's test unless
    ``equal_var``), or the paired differences are compared with zero if ``paired``.

    Args:
        x: First sample, shape ``(n,)`` with ``n >= 2``, in any unit.
        y: Optional second sample, shape ``(m,)`` with ``m >= 2``, same unit. It must
            have the shape of ``x`` when ``paired``.
        popmean: Hypothesised mean for the one-sample test, in the unit of ``x``.
        paired: Treat ``x`` and ``y`` as paired observations.
        equal_var: Assume equal variances (pooled test) for independent samples.

    Returns:
        A :class:`TestResult` with ``statistic`` (t) and ``df``.

    Raises:
        DimensionError: If ``paired`` and the samples differ in shape, or a sample is
            not 1-D.
        ValueError: If a sample has fewer than 2 observations or is not finite,
            ``popmean`` is given together with ``y``, or ``paired`` is set without ``y``.

    Example:
        >>> from laskin.stats import t_test
        >>> r = t_test([1.0, 2.0, 3.0, 4.0], popmean=2.5)
        >>> r.statistic, r.df
        (0.0, 3.0)

    Reference:
        SciPy ``scipy.stats.ttest_1samp``, ``ttest_ind``, ``ttest_rel``; Welch, B. L.
        (1947). The generalization of Student's problem. Biometrika 34, 28-35.
    """
    xa = sample_1d(x, "x")
    if y is None:
        if paired:
            raise ValueError("paired test needs y")
        one = sps.ttest_1samp(xa, 0.0 if popmean is None else float(popmean))
        return TestResult(as_float(one.statistic), as_float(one.pvalue), float(xa.size - 1))
    if popmean is not None:
        raise ValueError("popmean applies to the one-sample test only; do not pass y")
    ya = sample_1d(y, "y")
    if paired:
        same_shape(xa, ya, "y")
        rel = sps.ttest_rel(xa, ya)
        return TestResult(as_float(rel.statistic), as_float(rel.pvalue), float(xa.size - 1))
    ind = sps.ttest_ind(xa, ya, equal_var=equal_var)
    return TestResult(as_float(ind.statistic), as_float(ind.pvalue), as_float(ind.df))


def chi_squared_test(
    observed: ArrayLike, expected: ArrayLike | None = None, *, ddof: int = 0
) -> TestResult:
    """Chi-squared goodness-of-fit test on category counts.

    Args:
        observed: Observed counts, shape ``(k,)`` with ``k >= 2``, non-negative.
        expected: Expected counts, shape ``(k,)``, same total as ``observed``.
            Default: uniform.
        ddof: Number of fitted parameters; the degrees of freedom are ``k - 1 - ddof``.

    Returns:
        A :class:`TestResult` with ``statistic`` (chi-squared) and ``df``.

    Raises:
        DimensionError: If ``expected`` and ``observed`` differ in shape.
        ValueError: If a count is negative or not finite, ``k < 2``, or the degrees of
            freedom would not be positive.

    Example:
        >>> from laskin.stats import chi_squared_test
        >>> r = chi_squared_test([10.0, 10.0, 10.0])
        >>> r.statistic, r.pvalue
        (0.0, 1.0)

    Reference:
        SciPy ``scipy.stats.chisquare``; Pearson, K. (1900). On the criterion that a
        given system of deviations is such that it can be reasonably supposed to have
        arisen from random sampling. Philosophical Magazine 50, 157-175.
    """
    obs = sample_1d(observed, "observed")
    if np.any(obs < 0.0):
        raise ValueError("observed counts must not be negative")
    df = obs.size - 1 - int(ddof)
    if df < 1:
        raise ValueError(f"degrees of freedom must be positive, received {df}")
    exp = None
    if expected is not None:
        exp = sample_1d(expected, "expected")
        same_shape(obs, exp, "expected")
    res = sps.chisquare(obs, exp, ddof=int(ddof))
    return TestResult(as_float(res.statistic), as_float(res.pvalue), float(df))


def f_test(x: ArrayLike, y: ArrayLike) -> TestResult:
    """Two-sided F test for equality of the variances of two samples.

    Args:
        x: First sample, shape ``(n,)`` with ``n >= 2``, in any unit.
        y: Second sample, shape ``(m,)`` with ``m >= 2``, same unit.

    Returns:
        A :class:`TestResult`. ``statistic`` is ``var(x) / var(y)``, ``df = n - 1`` and
        ``df2 = m - 1``.

    Raises:
        DimensionError: If a sample is not 1-D.
        ValueError: If a sample has fewer than 2 observations, is not finite, or has
            zero variance.

    Example:
        >>> from laskin.stats import f_test
        >>> r = f_test([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
        >>> round(r.statistic, 12), r.df, r.df2
        (0.25, 3.0, 3.0)

    Reference:
        SciPy ``scipy.stats.f``; Snedecor, G. W. and Cochran, W. G. (1989).
        Statistical Methods, 8th ed., section 4.14.
    """
    xa = sample_1d(x, "x")
    ya = sample_1d(y, "y")
    vx, vy = float(np.var(xa, ddof=1)), float(np.var(ya, ddof=1))
    if vx == 0.0 or vy == 0.0:
        raise ValueError("F test is undefined for a sample with zero variance")
    stat = vx / vy
    dfn, dfd = xa.size - 1, ya.size - 1
    p = 2.0 * min(as_float(sps.f.cdf(stat, dfn, dfd)), as_float(sps.f.sf(stat, dfn, dfd)))
    return TestResult(stat, min(p, 1.0), float(dfn), float(dfd))


def ks_test(x: ArrayLike, reference: ArrayLike | Distribution) -> TestResult:
    """Kolmogorov-Smirnov test against a distribution or a second sample.

    Args:
        x: Sample, shape ``(n,)`` with ``n >= 2``, in any unit.
        reference: A :class:`~laskin.stats.Distribution` for the one-sample test, or a
            second sample, shape ``(m,)``, same unit, for the two-sample test.

    Returns:
        A :class:`TestResult`; ``statistic`` is the maximum distance between the
        cumulative distributions.

    Raises:
        TypeError: If ``reference`` is a string (a distribution name is not accepted).
        DimensionError: If a sample is not 1-D.
        ValueError: If a sample has fewer than 2 observations or is not finite.

    Example:
        >>> from laskin.stats import ks_test, normal
        >>> r = ks_test([-0.5, 0.1, 0.4, 1.0], normal(0.0, 1.0))
        >>> 0.0 < r.pvalue <= 1.0
        True

    Reference:
        SciPy ``scipy.stats.kstest`` and ``ks_2samp``; Massey, F. J. (1951). The
        Kolmogorov-Smirnov test for goodness of fit. JASA 46, 68-78.
    """
    xa = sample_1d(x, "x")
    if isinstance(reference, str):
        raise TypeError("reference must be a Distribution or an array, not a name")
    if isinstance(reference, Distribution):
        one = sps.kstest(xa, reference.frozen.cdf)
        return TestResult(as_float(one.statistic), as_float(one.pvalue))
    ya = sample_1d(reference, "reference")
    two = sps.ks_2samp(xa, ya)
    return TestResult(as_float(two.statistic), as_float(two.pvalue))


def wilcoxon_test(x: ArrayLike, y: ArrayLike | None = None) -> TestResult:
    """Wilcoxon signed-rank test.

    Tests whether the differences ``x - y`` (or ``x`` alone) are symmetric about zero.

    Args:
        x: Sample or first paired sample, shape ``(n,)`` with ``n >= 2``, in any unit.
        y: Optional second paired sample, shape ``(n,)``, same unit.

    Returns:
        A :class:`TestResult`; ``statistic`` is the smaller sum of signed ranks.

    Raises:
        DimensionError: If ``y`` does not have the shape of ``x``, or a sample is not
            1-D.
        ValueError: If a sample has fewer than 2 observations or is not finite, or the
            differences are all zero.

    Example:
        >>> from laskin.stats import wilcoxon_test
        >>> r = wilcoxon_test([1.0, 2.0, -0.5, 3.0, 4.0, 2.5])
        >>> r.statistic
        1.0

    Reference:
        SciPy ``scipy.stats.wilcoxon``; Wilcoxon, F. (1945). Individual comparisons by
        ranking methods. Biometrics Bulletin 1, 80-83.
    """
    xa = sample_1d(x, "x")
    if y is None:
        diff = xa
    else:
        ya = sample_1d(y, "y")
        if ya.shape != xa.shape:
            raise DimensionError(xa.shape, ya.shape, context="y")
        diff = xa - ya
    if not np.any(diff != 0.0):
        raise ValueError("differences are all zero; the test is undefined")
    res = sps.wilcoxon(diff)
    return TestResult(as_float(res.statistic), as_float(res.pvalue))
