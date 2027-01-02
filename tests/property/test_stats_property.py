"""Property 9: merged statistics equal single-pass statistics.

**Property 9: Merged statistics equal single-pass statistics.**
**Validates: Requirements 9.2**

For any data and any way of splitting it into consecutive chunks (empty chunks allowed),
the statistics built by ``update_stats`` (left fold) and by ``merge_stats`` (chunks
computed independently, then merged) match the single-pass ``running_stats`` of the whole
sample, and the independent NumPy two-pass reference.

Generators and tolerances
-------------------------
Data are finite floats in ``[-1e3, 1e3]``. "Well-conditioned" (Requirement 9.2) is enforced
by ``assume``: the sample standard deviation must be at least 5 % of the largest magnitude,
so the variance condition number ``1 + (mean / std)^2`` stays below about 400 and 1e-12 is
attainable. The variance is compared with relative tolerance 1e-12. The mean is compared
with relative tolerance 1e-12 against ``max(|mean|, std)``, because a mean near zero has no
meaningful relative error. No tolerance is loosened.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from laskin.stats import RunningStats, merge_stats, running_stats, update_stats

_SETTINGS = settings(max_examples=200, deadline=None)
_RTOL = 1e-12

_data = st.lists(
    st.floats(
        min_value=-1e3,
        max_value=1e3,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
    min_size=2,
    max_size=200,
)
_cuts = st.lists(st.integers(min_value=0, max_value=200), max_size=8)


def _chunks(x: np.ndarray, cuts: list[int]) -> list[np.ndarray]:
    bounds = [0, *sorted(min(c, x.size) for c in cuts), x.size]
    return [x[lo:hi] for lo, hi in pairwise(bounds)]


def _check(s: RunningStats, whole: RunningStats, x: np.ndarray) -> None:
    std = float(np.std(x, ddof=1))
    assert s.n == whole.n == x.size
    for ref_mean, ref_var in ((whole.mean, whole.variance), (float(np.mean(x)), std**2)):
        assert abs(s.mean - ref_mean) <= _RTOL * max(abs(ref_mean), std)
        assert abs(s.variance - ref_var) <= _RTOL * ref_var


# Feature: laskin, Property 9
@pytest.mark.req("9.2")
@_SETTINGS
@given(data=_data, cuts=_cuts)
def test_property_9_merged_statistics_equal_single_pass(data: list[float], cuts: list[int]) -> None:
    x = np.asarray(data, dtype=float)
    std = float(np.std(x, ddof=1))
    assume(std >= 0.05 * float(np.max(np.abs(x))))  # well-conditioned data

    whole = running_stats(x)
    parts = _chunks(x, cuts)

    folded = RunningStats()
    for p in parts:
        folded = update_stats(folded, p)
    _check(folded, whole, x)

    merged = RunningStats()
    for p in parts:
        merged = merge_stats(merged, running_stats(p))
    _check(merged, whole, x)
