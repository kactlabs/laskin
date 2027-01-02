"""Report kernel timings under pytest. Never fails on speed (requirement 19.6).

Run with ``pytest benchmarks -s``. The directory is outside ``testpaths``, so a normal test
run skips it.
"""
from __future__ import annotations

import pytest
from bench_kernels import Kernel, _kernels, best_time


@pytest.mark.parametrize("kernel", _kernels(), ids=lambda k: k.name)
def test_kernel_time_reported(kernel: Kernel) -> None:
    t = best_time(kernel.run, 3)
    print(f"\n{kernel.name}: {t:.5f} s")
    assert t >= 0.0
