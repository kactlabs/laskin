"""Streaming mean and variance with Welford/Chan merging.

Data are in any consistent unit; the mean carries that unit and the variance its
square. All states are immutable, so updating or merging never modifies an input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from laskin.stats._common import sample_1d

__all__ = ["RunningStats", "merge_stats", "running_stats", "update_stats"]


@dataclass(frozen=True, slots=True)
class RunningStats:
    """Sufficient statistics for the mean and variance of a stream.

    Attributes:
        n: Number of observations seen.
        mean_value: Running mean, in the unit of the data (0.0 when ``n == 0``).
        m2: Sum of squared deviations from the mean, in the unit squared.
    """

    n: int = 0
    mean_value: float = 0.0
    m2: float = 0.0

    @property
    def mean(self) -> float:
        """Sample mean, in the unit of the data."""
        if self.n == 0:
            raise ValueError("no observations: the mean is undefined")
        return self.mean_value

    @property
    def variance(self) -> float:
        """Unbiased sample variance (``ddof=1``), in the unit squared."""
        if self.n < 2:
            raise ValueError(f"variance needs at least 2 observations, received {self.n}")
        return self.m2 / (self.n - 1)

    @property
    def std(self) -> float:
        """Sample standard deviation, in the unit of the data."""
        return float(np.sqrt(self.variance))


def merge_stats(a: RunningStats, b: RunningStats) -> RunningStats:
    """Combine the statistics of two disjoint samples.

    Args:
        a: Statistics of the first sample.
        b: Statistics of the second sample.

    Returns:
        A new :class:`RunningStats` equal to the statistics of the concatenated data.

    Raises:
        None: States are already validated; shape errors arise when they are built.

    Example:
        >>> from laskin.stats import merge_stats, running_stats
        >>> m = merge_stats(running_stats([1.0, 2.0]), running_stats([3.0, 4.0]))
        >>> m.n, m.mean, m.variance
        (4, 2.5, 1.6666666666666667)

    Reference:
        Chan, T. F., Golub, G. H. and LeVeque, R. J. (1983). Algorithms for computing
        the sample variance. The American Statistician 37(3), 242-247.
    """
    if a.n == 0:
        return b
    if b.n == 0:
        return a
    n = a.n + b.n
    delta = b.mean_value - a.mean_value
    mean = a.mean_value + delta * (b.n / n)
    m2 = a.m2 + b.m2 + delta * delta * (a.n * b.n / n)
    return RunningStats(n=n, mean_value=mean, m2=m2)


def running_stats(x: ArrayLike) -> RunningStats:
    """Compute streaming statistics of one chunk of data.

    Args:
        x: Observations, shape ``(n,)`` with ``n >= 0``, in any unit.

    Returns:
        A :class:`RunningStats`; an empty ``x`` gives the empty state.

    Raises:
        DimensionError: If ``x`` is not 1-D.
        ValueError: If a value is not finite.

    Example:
        >>> from laskin.stats import running_stats
        >>> s = running_stats([1.0, 2.0, 3.0, 4.0])
        >>> s.n, s.mean, s.variance
        (4, 2.5, 1.6666666666666667)

    Reference:
        Welford, B. P. (1962). Note on a method for calculating corrected sums of
        squares and products. Technometrics 4(3), 419-420.
    """
    arr = sample_1d(x, "x", minimum=0)
    if arr.size == 0:
        return RunningStats()
    mean = float(np.mean(arr))
    m2 = float(np.sum((arr - mean) ** 2))
    return RunningStats(n=int(arr.size), mean_value=mean, m2=m2)


def update_stats(state: RunningStats, x: ArrayLike) -> RunningStats:
    """Fold a new chunk of observations into existing statistics.

    Args:
        state: Statistics of the data seen so far.
        x: New observations, shape ``(n,)`` with ``n >= 0``, in the same unit.

    Returns:
        A new :class:`RunningStats`; ``state`` is not modified.

    Raises:
        DimensionError: If ``x`` is not 1-D.
        ValueError: If a value is not finite.

    Example:
        >>> from laskin.stats import running_stats, update_stats
        >>> s = update_stats(running_stats([1.0, 2.0]), [3.0, 4.0])
        >>> s.n, s.mean, s.variance
        (4, 2.5, 1.6666666666666667)

    Reference:
        Welford, B. P. (1962). Technometrics 4(3), 419-420; Chan, T. F., Golub, G. H.
        and LeVeque, R. J. (1983). The American Statistician 37(3), 242-247.
    """
    return merge_stats(state, running_stats(x))
