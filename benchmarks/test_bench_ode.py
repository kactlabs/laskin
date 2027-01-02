"""Report the laskin/SciPy time ratio under pytest. Never fails on speed (requirement 19.6).

Run with ``pytest benchmarks -s``. The directory is outside ``testpaths``, so a normal test
run skips it.
"""

from __future__ import annotations

import pytest
from bench_ode_vs_scipy import CASES, TARGET_RATIO, Case, best_time, run_laskin, run_scipy


@pytest.mark.req("19.6")
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_ratio_reported(case: Case) -> None:
    t_l = best_time(lambda: run_laskin(case), 3)
    t_s = best_time(lambda: run_scipy(case), 3)
    ratio = t_l / t_s
    print(f"\n{case.name}: laskin/scipy = {ratio:.2f} (target <= {TARGET_RATIO:g})")
    if ratio > TARGET_RATIO:
        pytest.skip(f"ratio {ratio:.2f} above target {TARGET_RATIO:g}; reported only")
