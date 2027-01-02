"""laskin.stats."""

from laskin.stats._descriptive import (
    Description,
    Regression,
    correlation,
    covariance,
    describe,
    linear_regression,
)
from laskin.stats._distributions import (
    Distribution,
    beta,
    chi_squared,
    exponential,
    f_distribution,
    gamma,
    lognormal,
    normal,
    student_t,
    uniform,
)
from laskin.stats._random import GaussMarkovPath, correlated_gaussian, gauss_markov
from laskin.stats._streaming import (
    RunningStats,
    merge_stats,
    running_stats,
    update_stats,
)
from laskin.stats._tests import (
    TestResult,
    chi_squared_test,
    f_test,
    ks_test,
    t_test,
    wilcoxon_test,
)

__all__ = [
    "Description",
    "Distribution",
    "GaussMarkovPath",
    "Regression",
    "RunningStats",
    "TestResult",
    "beta",
    "chi_squared",
    "chi_squared_test",
    "correlated_gaussian",
    "correlation",
    "covariance",
    "describe",
    "exponential",
    "f_distribution",
    "f_test",
    "gamma",
    "gauss_markov",
    "ks_test",
    "linear_regression",
    "lognormal",
    "merge_stats",
    "normal",
    "running_stats",
    "student_t",
    "t_test",
    "uniform",
    "update_stats",
    "wilcoxon_test",
]
