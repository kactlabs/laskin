"""Common continuous distributions, wrapping frozen ``scipy.stats`` distributions.

Sampling takes a :class:`numpy.random.Generator`, so results depend only on the seed
and the dependency versions. Variates are in the unit of the distribution's location
and scale parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sps

from laskin.stats._common import Array, finite_scalar, positive_scalar

__all__ = [
    "Distribution",
    "beta",
    "chi_squared",
    "exponential",
    "f_distribution",
    "gamma",
    "lognormal",
    "normal",
    "student_t",
    "uniform",
]


@dataclass(frozen=True, slots=True)
class Distribution:
    """A frozen continuous probability distribution.

    Attributes:
        name: SciPy name of the distribution, for example ``"norm"``.
        params: Parameters as documented by the factory that built it.
        frozen: The underlying frozen ``scipy.stats`` distribution.
    """

    name: str
    params: tuple[float, ...]
    frozen: Any

    def pdf(self, x: ArrayLike) -> Array:
        """Probability density at ``x`` (1 / unit of ``x``), same shape as ``x``."""
        out: Array = np.asarray(self.frozen.pdf(np.asarray(x, dtype=float)), dtype=float)
        return out

    def cdf(self, x: ArrayLike) -> Array:
        """Cumulative probability at ``x``, same shape as ``x``."""
        out: Array = np.asarray(self.frozen.cdf(np.asarray(x, dtype=float)), dtype=float)
        return out

    def sf(self, x: ArrayLike) -> Array:
        """Survival function ``1 - cdf`` at ``x``, same shape as ``x``."""
        out: Array = np.asarray(self.frozen.sf(np.asarray(x, dtype=float)), dtype=float)
        return out

    def ppf(self, q: ArrayLike) -> Array:
        """Quantile (inverse cdf) at probabilities ``q`` in ``[0, 1]``, same shape as ``q``."""
        out: Array = np.asarray(self.frozen.ppf(np.asarray(q, dtype=float)), dtype=float)
        return out

    @property
    def mean(self) -> float:
        """Distribution mean (``nan`` or ``inf`` when it does not exist)."""
        return float(self.frozen.mean())

    @property
    def variance(self) -> float:
        """Distribution variance (``nan`` or ``inf`` when it does not exist)."""
        return float(self.frozen.var())

    def rvs(self, rng: np.random.Generator, size: int | tuple[int, ...] | None = None) -> Array:
        """Draw random variates.

        Args:
            rng: Source of randomness.
            size: Output shape. ``None`` gives a 0-d array.

        Returns:
            Samples of shape ``size``.

        Raises:
            TypeError: If ``rng`` is not a :class:`numpy.random.Generator`.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator, received {type(rng).__name__}")
        out: Array = np.asarray(self.frozen.rvs(size=size, random_state=rng), dtype=float)
        return out


def normal(mean: float, std: float) -> Distribution:
    """Build a normal distribution.

    Args:
        mean: Mean, in any unit.
        std: Standard deviation, same unit as ``mean``, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(mean, std)``.

    Raises:
        ValueError: If ``std`` is not positive or a parameter is not finite.

    Example:
        >>> from laskin.stats import normal
        >>> float(normal(0.0, 1.0).cdf(0.0))
        0.5

    Reference:
        SciPy ``scipy.stats.norm``; Johnson, N. L., Kotz, S. and Balakrishnan, N.
        (1994). Continuous Univariate Distributions, vol. 1, chapter 13.
    """
    m, s = finite_scalar(mean, "mean"), positive_scalar(std, "std")
    return Distribution("norm", (m, s), sps.norm(loc=m, scale=s))


def uniform(low: float, high: float) -> Distribution:
    """Build a uniform distribution on ``[low, high]``.

    Args:
        low: Lower bound, in any unit.
        high: Upper bound, same unit, greater than ``low``.

    Returns:
        A :class:`Distribution`; ``params`` is ``(low, high)``.

    Raises:
        ValueError: If ``high`` is not greater than ``low`` or a bound is not finite.

    Example:
        >>> from laskin.stats import uniform
        >>> float(uniform(0.0, 4.0).pdf(1.0))
        0.25

    Reference:
        SciPy ``scipy.stats.uniform``; Johnson, Kotz and Balakrishnan (1995).
        Continuous Univariate Distributions, vol. 2, chapter 26.
    """
    lo, hi = finite_scalar(low, "low"), finite_scalar(high, "high")
    if hi <= lo:
        raise ValueError(f"high must be greater than low, received {lo} and {hi}")
    return Distribution("uniform", (lo, hi), sps.uniform(loc=lo, scale=hi - lo))


def exponential(scale: float) -> Distribution:
    """Build an exponential distribution with mean ``scale``.

    Args:
        scale: Mean (1 / rate), in any unit, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(scale,)``.

    Raises:
        ValueError: If ``scale`` is not positive and finite.

    Example:
        >>> from laskin.stats import exponential
        >>> exponential(2.0).mean
        2.0

    Reference:
        SciPy ``scipy.stats.expon``; Johnson, Kotz and Balakrishnan (1994).
        Continuous Univariate Distributions, vol. 1, chapter 19.
    """
    s = positive_scalar(scale, "scale")
    return Distribution("expon", (s,), sps.expon(scale=s))


def lognormal(mu: float, sigma: float) -> Distribution:
    """Build a lognormal distribution; ``log(X)`` is normal with mean ``mu``.

    Args:
        mu: Mean of ``log(X)``, dimensionless.
        sigma: Standard deviation of ``log(X)``, dimensionless, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(mu, sigma)``.

    Raises:
        ValueError: If ``sigma`` is not positive or a parameter is not finite.

    Example:
        >>> from laskin.stats import lognormal
        >>> round(float(lognormal(0.0, 1.0).cdf(1.0)), 12)
        0.5

    Reference:
        SciPy ``scipy.stats.lognorm``; Johnson, Kotz and Balakrishnan (1994).
        Continuous Univariate Distributions, vol. 1, chapter 14.
    """
    m, s = finite_scalar(mu, "mu"), positive_scalar(sigma, "sigma")
    return Distribution("lognorm", (m, s), sps.lognorm(s, scale=float(np.exp(m))))


def gamma(shape: float, scale: float) -> Distribution:
    """Build a gamma distribution.

    Args:
        shape: Shape parameter, dimensionless, positive.
        scale: Scale parameter, in any unit, positive. The mean is ``shape * scale``.

    Returns:
        A :class:`Distribution`; ``params`` is ``(shape, scale)``.

    Raises:
        ValueError: If a parameter is not positive and finite.

    Example:
        >>> from laskin.stats import gamma
        >>> gamma(2.0, 3.0).mean
        6.0

    Reference:
        SciPy ``scipy.stats.gamma``; Johnson, Kotz and Balakrishnan (1994).
        Continuous Univariate Distributions, vol. 1, chapter 17.
    """
    a, s = positive_scalar(shape, "shape"), positive_scalar(scale, "scale")
    return Distribution("gamma", (a, s), sps.gamma(a, scale=s))


def beta(a: float, b: float) -> Distribution:
    """Build a beta distribution on ``[0, 1]``.

    Args:
        a: First shape parameter, dimensionless, positive.
        b: Second shape parameter, dimensionless, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(a, b)``.

    Raises:
        ValueError: If a parameter is not positive and finite.

    Example:
        >>> from laskin.stats import beta
        >>> beta(2.0, 2.0).mean
        0.5

    Reference:
        SciPy ``scipy.stats.beta``; Johnson, Kotz and Balakrishnan (1995).
        Continuous Univariate Distributions, vol. 2, chapter 25.
    """
    pa, pb = positive_scalar(a, "a"), positive_scalar(b, "b")
    return Distribution("beta", (pa, pb), sps.beta(pa, pb))


def student_t(df: float) -> Distribution:
    """Build a Student t distribution.

    Args:
        df: Degrees of freedom, dimensionless, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(df,)``.

    Raises:
        ValueError: If ``df`` is not positive and finite.

    Example:
        >>> from laskin.stats import student_t
        >>> float(student_t(5.0).cdf(0.0))
        0.5

    Reference:
        SciPy ``scipy.stats.t``; Johnson, Kotz and Balakrishnan (1995). Continuous
        Univariate Distributions, vol. 2, chapter 28.
    """
    d = positive_scalar(df, "df")
    return Distribution("t", (d,), sps.t(d))


def chi_squared(df: float) -> Distribution:
    """Build a chi-squared distribution.

    Args:
        df: Degrees of freedom, dimensionless, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(df,)``.

    Raises:
        ValueError: If ``df`` is not positive and finite.

    Example:
        >>> from laskin.stats import chi_squared
        >>> chi_squared(4.0).mean
        4.0

    Reference:
        SciPy ``scipy.stats.chi2``; Johnson, Kotz and Balakrishnan (1994).
        Continuous Univariate Distributions, vol. 1, chapter 18.
    """
    d = positive_scalar(df, "df")
    return Distribution("chi2", (d,), sps.chi2(d))


def f_distribution(dfn: float, dfd: float) -> Distribution:
    """Build an F distribution.

    Args:
        dfn: Numerator degrees of freedom, dimensionless, positive.
        dfd: Denominator degrees of freedom, dimensionless, positive.

    Returns:
        A :class:`Distribution`; ``params`` is ``(dfn, dfd)``.

    Raises:
        ValueError: If a parameter is not positive and finite.

    Example:
        >>> from laskin.stats import f_distribution
        >>> round(f_distribution(4.0, 6.0).mean, 12)
        1.5

    Reference:
        SciPy ``scipy.stats.f``; Johnson, Kotz and Balakrishnan (1995). Continuous
        Univariate Distributions, vol. 2, chapter 27.
    """
    n, d = positive_scalar(dfn, "dfn"), positive_scalar(dfd, "dfd")
    return Distribution("f", (n, d), sps.f(n, d))
