"""Descriptive statistics, covariance, correlation and linear regression.

Thin wrappers over ``scipy.stats`` and NumPy. Data are in any consistent unit; results
carry the unit of the input (variance in unit squared). Observations are rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sps

from laskin.errors import DimensionError
from laskin.stats._common import Array, as_float, same_shape, sample_1d

__all__ = [
    "Description",
    "Regression",
    "correlation",
    "covariance",
    "describe",
    "linear_regression",
]


@dataclass(frozen=True, slots=True)
class Description:
    """Summary statistics of a sample.

    Attributes:
        n: Number of observations.
        mean: Sample mean, in the unit of the data.
        variance: Unbiased sample variance (``ddof=1``), in the unit squared.
        std: Square root of ``variance``, in the unit of the data.
        skewness: Biased sample skewness (Fisher-Pearson), dimensionless.
        kurtosis: Biased excess kurtosis (Fisher, normal is 0), dimensionless.
        minimum: Smallest value.
        maximum: Largest value.
    """

    n: int
    mean: float
    variance: float
    std: float
    skewness: float
    kurtosis: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True)
class Regression:
    """Result of a simple linear regression ``y = intercept + slope * x``.

    Attributes:
        slope: Slope, in unit of ``y`` per unit of ``x``.
        intercept: Intercept, in the unit of ``y``.
        rvalue: Pearson correlation coefficient, dimensionless.
        pvalue: Two-sided p-value of the null hypothesis that the slope is zero.
        slope_stderr: Standard error of ``slope``.
        intercept_stderr: Standard error of ``intercept``.
    """

    slope: float
    intercept: float
    rvalue: float
    pvalue: float
    slope_stderr: float
    intercept_stderr: float


def describe(x: ArrayLike) -> Description:
    """Compute summary statistics of a sample.

    Args:
        x: Observations, shape ``(n,)`` with ``n >= 2``, in any unit.

    Returns:
        A :class:`Description`. Variance uses ``ddof=1``; skewness and kurtosis are
        the biased estimators of ``scipy.stats``.

    Raises:
        DimensionError: If ``x`` is not 1-D.
        ValueError: If ``x`` has fewer than 2 observations or is not finite.

    Example:
        >>> from laskin.stats import describe
        >>> d = describe([1.0, 2.0, 3.0, 4.0])
        >>> d.n, d.mean, d.variance
        (4, 2.5, 1.6666666666666667)

    Reference:
        SciPy ``scipy.stats.skew`` and ``scipy.stats.kurtosis``; Joanes, D. N. and
        Gill, C. A. (1998). Comparing measures of sample skewness and kurtosis.
        The Statistician 47(1), 183-189.
    """
    arr = sample_1d(x, "x")
    std = float(np.std(arr, ddof=1))
    return Description(
        n=int(arr.size),
        mean=float(np.mean(arr)),
        variance=float(np.var(arr, ddof=1)),
        std=std,
        skewness=as_float(sps.skew(arr)),
        kurtosis=as_float(sps.kurtosis(arr)),
        minimum=float(np.min(arr)),
        maximum=float(np.max(arr)),
    )


def _observations(data: ArrayLike) -> Array:
    arr: Array = np.asarray(data, dtype=float)
    if arr.ndim != 2:
        raise DimensionError((arr.size, 1), arr.shape, context="data")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data must be finite")
    if arr.shape[0] < 2:
        raise ValueError(f"data needs at least 2 observations, received {arr.shape[0]}")
    return arr


def covariance(data: ArrayLike) -> Array:
    """Compute the sample covariance matrix (``ddof=1``).

    Args:
        data: Observations, shape ``(n_obs, n_vars)`` with ``n_obs >= 2``. Each column
            is one variable, in its own unit.

    Returns:
        Covariance, shape ``(n_vars, n_vars)``. Entry ``(i, j)`` has the unit of
        variable ``i`` times the unit of variable ``j``.

    Raises:
        DimensionError: If ``data`` is not 2-D.
        ValueError: If there are fewer than 2 observations or a value is not finite.

    Example:
        >>> import numpy as np
        >>> from laskin.stats import covariance
        >>> covariance(np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])).tolist()
        [[1.0, 2.0], [2.0, 4.0]]

    Reference:
        NumPy ``numpy.cov``; Press, W. H. et al. (2007). Numerical Recipes, 3rd ed.,
        section 14.5.
    """
    arr = _observations(data)
    out: Array = np.atleast_2d(np.cov(arr, rowvar=False))
    return out


def correlation(data: ArrayLike) -> Array:
    """Compute the Pearson correlation matrix.

    Args:
        data: Observations, shape ``(n_obs, n_vars)`` with ``n_obs >= 2``. Each column
            is one variable, in any unit.

    Returns:
        Correlation, shape ``(n_vars, n_vars)``, dimensionless, with unit diagonal.

    Raises:
        DimensionError: If ``data`` is not 2-D.
        ValueError: If there are fewer than 2 observations, a value is not finite, or
            a column has zero variance.

    Example:
        >>> import numpy as np
        >>> from laskin.stats import correlation
        >>> correlation(np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])).tolist()
        [[1.0, 1.0], [1.0, 1.0]]

    Reference:
        NumPy ``numpy.corrcoef``; Press, W. H. et al. (2007). Numerical Recipes, 3rd
        ed., section 14.5.
    """
    arr = _observations(data)
    if np.any(np.ptp(arr, axis=0) == 0.0):
        raise ValueError("correlation is undefined for a column with zero variance")
    out: Array = np.atleast_2d(np.corrcoef(arr, rowvar=False))
    return out


def linear_regression(x: ArrayLike, y: ArrayLike) -> Regression:
    """Fit ``y = intercept + slope * x`` by ordinary least squares.

    Args:
        x: Predictor, shape ``(n,)`` with ``n >= 3``, in any unit.
        y: Response, shape ``(n,)``, in any unit.

    Returns:
        A :class:`Regression` with slope, intercept, correlation, p-value and the
        standard errors of slope and intercept.

    Raises:
        DimensionError: If ``x`` is not 1-D or ``y`` has a different shape.
        ValueError: If there are fewer than 3 points, a value is not finite, or all
            ``x`` values are identical.

    Example:
        >>> from laskin.stats import linear_regression
        >>> r = linear_regression([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
        >>> round(r.slope, 12), round(r.intercept, 12)
        (2.0, 1.0)

    Reference:
        SciPy ``scipy.stats.linregress``; Draper, N. R. and Smith, H. (1998). Applied
        Regression Analysis, 3rd ed., chapter 1.
    """
    xa = sample_1d(x, "x", minimum=3)
    ya = sample_1d(y, "y", minimum=3)
    same_shape(xa, ya, "y")
    if np.ptp(xa) == 0.0:
        raise ValueError("all x values are identical; the slope is undefined")
    res = sps.linregress(xa, ya)
    return Regression(
        slope=as_float(res.slope),
        intercept=as_float(res.intercept),
        rvalue=as_float(res.rvalue),
        pvalue=as_float(res.pvalue),
        slope_stderr=as_float(res.stderr),
        intercept_stderr=as_float(res.intercept_stderr),
    )
